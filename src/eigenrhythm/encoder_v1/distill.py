"""Two-Stage Training & Distillation Pipeline for EigenRhythmEncoderV1.

Stage 1 (`AM-RADIO`-style Multi-Teacher Distillation):
  - Joint cosine + smooth-L1 distillation against:
      1. `OMAR-RQ` full-mix `K=6` temporal x `G=3` depth-group (`1024-d`) embeddings
      2. `HTDemucs` 4-stem `OMAR-RQ` (`drums, bass, other, vocals`) embeddings, strictly masked by
         ground-truth `stem_active` so silent stems never corrupt stem projections
      3. `MuQ-MuLan` 512-d music-text embeddings
      4. Ground-truth `HTDemucs` stem RMS activity gates (BCE + MSE) so instrumental tracks yield
         `vocal_activity ~= 0` with zero `HTDemucs` at inference
      5. 16-d dynamics + 6-d universal structural trajectory scalars (Smooth-L1)
      6. Compact-space relational geometry preservation (pairwise cosine affinity inside the 256-d
         serving bottleneck matches the teacher cosine affinity matrix)
  - Per-teacher homoscedastic uncertainty weighting (`exp(-s_i) * L_i + s_i`, clamped) so no single
    teacher dominates gradient magnitude.

Stage 2 (End-to-End Global `ListenBrainz` `SigLIP` Taste Alignment + Stage 1 Acoustic Anchor):
  - Graded pairwise `SigLIP` loss (`arXiv:2303.15343`) over global `ListenBrainz`
    `similar-recordings` / `similar-artists` + `MusicBrainz` graph pairs (same-artist off-diagonal
    pairs masked so they are never treated as false negatives).
  - Optional spectral PureSVD / ELSA macro-scene cosine anchor (`cf_svd` head).
  - Stage 1 acoustic anchor regularization on `stream_compact`, `stem_active`, `mulan_emb`, and
    `dynamics_16` so global CF fine-tuning closes the MIR-to-RecSys gap WITHOUT forgetting
    fine-grained timbre, vocal activity gating, or stem disentanglement.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.model import EigenRhythmEncoderV1


def cosine_smooth_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    cosine_weight: float = 0.7,
    l1_weight: float = 0.3,
) -> torch.Tensor:
    """AM-RADIO-style joint cosine + dimension-invariant Smooth-L1 distillation loss along last dim."""
    p_n = F.normalize(pred.float(), dim=-1)
    t_n = F.normalize(target.float(), dim=-1)
    cos_l = 1.0 - (p_n * t_n).sum(dim=-1)
    # Scale unit-norm coordinates by sqrt(D) so Smooth-L1 stays O(1) across D=256/512/1024
    scale_d = math.sqrt(float(p_n.shape[-1]))
    l1_l = F.smooth_l1_loss(p_n * scale_d, t_n * scale_d, reduction="none", beta=0.5).mean(dim=-1)
    per_elem = cosine_weight * cos_l + l1_weight * l1_l

    if mask is not None:
        m = mask.float()
        denom = m.sum()
        if denom <= 0:
            return pred.sum() * 0.0
        return (per_elem * m).sum() / denom
    return per_elem.mean()


def relational_affinity_loss(
    student_emb: torch.Tensor,
    teacher_emb: torch.Tensor,
    *,
    center_teacher: bool = True,
) -> torch.Tensor:
    """Preserve pairwise cosine similarity geometry inside the compact 256-d serving space.

    Centers `teacher_emb` across the batch when `center_teacher=True` and `B >= 4` so anisotropic
    teacher cones (e.g. raw MuQ-MuLan or loudness-dominated OMAR-RQ) do not collapse target affinities.
    """
    if student_emb.shape[0] < 2:
        return student_emb.sum() * 0.0
    s_n = F.normalize(student_emb.float(), dim=-1)
    t = teacher_emb.float()
    if center_teacher and t.shape[0] >= 4:
        t = t - t.mean(dim=0, keepdim=True)
    t_n = F.normalize(t, dim=-1)
    s_sim = s_n @ s_n.T
    t_sim = t_n @ t_n.T
    return F.mse_loss(s_sim, t_sim)


class AMRadioMultiTeacherLoss(nn.Module):
    """Prior-calibrated uncertainty-weighted AM-RADIO multi-teacher distillation loss for Stage 1.

    Critical Phase 6d signal-math safeguards:
      1. Prior teacher weights (`DEFAULT_TEACHER_WEIGHTS`) prioritize `mulan` (2.5) and
         MuLan-primary `compact_rel` (1.5) over `mix_omar` (0.5) / `stem_omar` (0.5) so Stage 1
         never spends 80% of its gradient budget matching raw OMAR-RQ's loudness PC1.
      2. Tight `log_var_bounds=(-0.7, 1.5)` prevent an easy narrow-cone teacher from hijacking
         uncertainty precision weights over an isotropic whitened teacher.
      3. `compact_rel` preserves a MuQ-MuLan-primary (0.80) + OMAR (0.20) centered relational
         affinity matrix instead of raw OMAR-RQ alone.
    """

    TEACHER_KEYS = ("mix_omar", "stem_omar", "mulan", "stem_gate", "dynamics", "compact_rel")
    DEFAULT_TEACHER_WEIGHTS: dict[str, float] = {
        "mulan": 2.5,
        "compact_rel": 1.5,
        "stem_gate": 1.0,
        "dynamics": 0.6,
        "mix_omar": 0.5,
        "stem_omar": 0.5,
    }

    def __init__(
        self,
        *,
        use_uncertainty_weighting: bool = True,
        teacher_weights: dict[str, float] | None = None,
        init_log_vars: dict[str, float] | None = None,
        log_var_bounds: tuple[float, float] = (-0.7, 1.5),
        compact_rel_mulan_weight: float = 0.80,
        center_relational_teachers: bool = True,
    ):
        super().__init__()
        self.use_uncertainty_weighting = bool(use_uncertainty_weighting)
        self.lo, self.hi = float(log_var_bounds[0]), float(log_var_bounds[1])
        self.compact_rel_mulan_weight = float(compact_rel_mulan_weight)
        self.center_relational_teachers = bool(center_relational_teachers)
        self.teacher_weights = {
            k: float((teacher_weights or {}).get(k, self.DEFAULT_TEACHER_WEIGHTS[k]))
            for k in self.TEACHER_KEYS
        }
        init = init_log_vars or {}
        self.log_vars = nn.ParameterDict({
            k: nn.Parameter(torch.tensor(float(init.get(k, 0.0)), dtype=torch.float32))
            for k in self.TEACHER_KEYS
        })

    def _combine(self, losses: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        total = None
        weights: dict[str, float] = {}
        for k, raw_l in losses.items():
            prior_w = self.teacher_weights.get(k, 1.0)
            if self.use_uncertainty_weighting:
                lv = self.log_vars[k].clamp(self.lo, self.hi)
                prec = torch.exp(-lv)
                eff_w = prior_w * prec
                # Offset by -lo so uncertainty penalty stays >= 0 even when log_var < 0
                term = eff_w * raw_l + 0.5 * prior_w * (lv - self.lo)
                weights[k] = float(eff_w.detach().item())
            else:
                term = prior_w * raw_l
                weights[k] = float(prior_w)
            total = term if total is None else (total + term)
        assert total is not None
        return total, weights

    def forward(
        self,
        out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Stage 1 multi-teacher distillation loss.

        Expected keys in `targets` (all float/bool tensors matching batch `B`):
          - `omar_mix`: `(B, K=6, G=3, 1024)` or `(B, K=6, 1024)`
          - `omar_stems`: `(B, 4, G=3, 1024)` or `(B, 4, K=6, G=3, 1024)`
          - `stem_active`: `(B, 4)` or `(B, K=6, 4)` float/bool ground-truth RMS activity gates
          - `mulan`: `(B, 512)`
          - `dynamics`: `(B, 16)`
          - optional `trajectory`: `(B, 6)`
        """
        if "stream_teacher_groups" not in out:
            raise ValueError("Stage 1 distillation requires encoder forward(..., return_teacher=True)")

        t_grp = out["stream_teacher_groups"]  # (B, 5, K, G, 1024)
        t_mean = out["stream_teacher"]        # (B, 5, K, 1024)
        B, _, K, G, _ = t_grp.shape

        # 1. Full-mix OMAR-RQ K=6 temporal distillation
        tgt_mix = targets["omar_mix"].float()
        if tgt_mix.ndim == 4:
            l_mix = cosine_smooth_l1_loss(t_grp[:, 0], tgt_mix)
            mix_teacher_pool = tgt_mix.mean(dim=(1, 2))  # (B, 1024)
        else:
            l_mix = cosine_smooth_l1_loss(t_mean[:, 0], tgt_mix)
            mix_teacher_pool = tgt_mix.mean(dim=1)

        # 2. 4-stem OMAR-RQ distillation (masked strictly by active stems!)
        tgt_stems = targets["omar_stems"].float()
        tgt_act = targets["stem_active"].float()  # (B, 4) or (B, K, 4)
        if tgt_act.ndim == 2:
            act_k = tgt_act.unsqueeze(1).expand(B, K, 4)
            act_chunk = tgt_act
        else:
            act_k = tgt_act
            act_chunk = tgt_act.mean(dim=1)

        if tgt_stems.ndim == 4:
            # Chunk-level 4-stem teacher (B, 4, G, 1024) — matches data/embeddings_v2/omar_stems!
            pred_stems = t_grp[:, 1:5].mean(dim=2)  # (B, 4, G, 1024)
            st_mask = (act_chunk > 0.1).unsqueeze(-1).expand(B, 4, G)
            l_stem = cosine_smooth_l1_loss(pred_stems, tgt_stems, mask=st_mask)
        elif tgt_stems.ndim == 5:
            # Per-token 4-stem teacher (B, 4, K, G, 1024)
            st_mask = (act_k.transpose(1, 2) > 0.1).unsqueeze(-1).expand(B, 4, K, G)
            l_stem = cosine_smooth_l1_loss(t_grp[:, 1:5], tgt_stems, mask=st_mask)
        else:
            pred_stems = t_mean[:, 1:5].mean(dim=2)  # (B, 4, 1024)
            l_stem = cosine_smooth_l1_loss(pred_stems, tgt_stems, mask=(act_chunk > 0.1))

        # 3. MuQ-MuLan 512-d music-text distillation (prefers pre-whitened target when provided)
        tgt_mulan = targets.get("mulan_whitened", targets["mulan"]).float()
        l_mulan = cosine_smooth_l1_loss(out["mulan_emb"], tgt_mulan)

        # 4. Per-stem, per-token RMS activity gate head (BCE + MSE against HTDemucs ground truth)
        bce_gate = F.binary_cross_entropy_with_logits(out["stem_active_logits"], act_k.clamp(0.0, 1.0))
        mse_gate = F.mse_loss(out["stem_active"], act_k.clamp(0.0, 1.0))
        l_gate = 0.65 * bce_gate + 0.35 * mse_gate

        # 5. Dynamics (16-d) + optional trajectory (6-d) distillation
        l_dyn = F.smooth_l1_loss(out["dynamics_16"], targets["dynamics"].float(), beta=0.1)
        if "trajectory" in targets and targets["trajectory"] is not None:
            l_dyn = l_dyn + 0.5 * F.smooth_l1_loss(out["trajectory"], targets["trajectory"].float(), beta=0.1)

        # 6. Compact 256-d relational geometry preservation against MuQ-MuLan-primary + OMAR fusion
        # (prevents compact serving bottleneck from collapsing onto raw OMAR-RQ loudness PC1!)
        compact_mix_pool = out["stream_compact"][:, 0].mean(dim=1)  # (B, 256)
        mu_rel = tgt_mulan
        om_rel = targets.get("omar_mix_whitened", mix_teacher_pool).float()
        if om_rel.ndim > 2:
            om_rel = om_rel.reshape(B, -1, om_rel.shape[-1]).mean(dim=1)
        if self.center_relational_teachers and B >= 4:
            mu_rel = mu_rel - mu_rel.mean(dim=0, keepdim=True)
            om_rel = om_rel - om_rel.mean(dim=0, keepdim=True)
        w_mu = self.compact_rel_mulan_weight
        w_om = max(0.0, 1.0 - w_mu)
        fused_teacher_pool = torch.cat(
            [w_mu * F.normalize(mu_rel, dim=-1), w_om * F.normalize(om_rel, dim=-1)], dim=-1
        )
        l_rel = relational_affinity_loss(compact_mix_pool, fused_teacher_pool, center_teacher=False)

        losses = {
            "mix_omar": l_mix,
            "stem_omar": l_stem,
            "mulan": l_mulan,
            "stem_gate": l_gate,
            "dynamics": l_dyn,
            "compact_rel": l_rel,
        }
        total, weights = self._combine(losses)
        metrics = {f"loss_{k}": float(v.detach().item()) for k, v in losses.items()}
        metrics.update({f"weight_{k}": w for k, w in weights.items()})
        metrics["loss_total"] = float(total.detach().item())
        return total, metrics


class Stage2SigLIPTasteLoss(nn.Module):
    """Stage 2 Global ListenBrainz SigLIP Taste Alignment + Stage 1 Acoustic Anchor Regularization.

    Combines:
      1. Graded pairwise SigLIP loss (`arXiv:2303.15343`) over `(z_a, z_b)` with graded targets
         `y_ij in [0, 1]` and same-artist off-diagonal masking.
      2. Optional spectral PureSVD / ELSA macro-scene cosine anchor (`cf_svd` vs `svd_targets`).
      3. Stage 1 acoustic anchor regularization over `stream_compact`, `stem_active`, `mulan_emb`,
         and `dynamics_16` so fine-tuning NEVER degrades timbre, stem disentanglement, or zero-shot
         MuQ-MuLan vibe search.
    """

    def __init__(
        self,
        *,
        init_scale: float = 12.0,
        init_bias: float = -2.0,
        anchor_weight: float = 1.0,
        svd_weight: float = 0.25,
    ):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))
        self.anchor_weight = float(anchor_weight)
        self.svd_weight = float(svd_weight)

    def siglip_loss(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Graded pairwise SigLIP loss on L2-normalized `(B, D)` batch pairs `(za, zb)`."""
        B = za.shape[0]
        device = za.device
        za_n = F.normalize(za.float(), dim=-1)
        zb_n = F.normalize(zb.float(), dim=-1)

        scale = self.logit_scale.exp().clamp(1.0, 40.0)
        sim = za_n @ zb_n.T  # (B, B)
        logits = scale * sim + self.logit_bias

        eye = torch.eye(B, dtype=torch.bool, device=device)
        if y_matrix is not None:
            y = y_matrix.to(device=device, dtype=torch.float32)
        else:
            y = torch.zeros((B, B), dtype=torch.float32, device=device)
            if pair_weights is not None:
                pw = pair_weights.to(device=device, dtype=torch.float32).clamp(0.15, 1.0)
                y = torch.diagonal_scatter(y, pw)
            else:
                y = torch.diagonal_scatter(y, torch.ones(B, device=device))

        ignore = torch.zeros((B, B), dtype=torch.bool, device=device)
        if artist_a is not None and artist_b is not None:
            same_art = artist_a.to(device).unsqueeze(1) == artist_b.to(device).unsqueeze(0)
            ignore = same_art & (~eye) & (y <= 0.0)

        valid = ~ignore
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pos_m = valid & (y > 0.0)
        neg_m = valid & (y <= 0.0)

        loss_pos = (bce * (0.5 + y))[pos_m].mean() if pos_m.any() else logits.sum() * 0.0
        loss_neg = bce[neg_m].mean() if neg_m.any() else logits.sum() * 0.0
        return loss_pos + loss_neg

    def acoustic_anchor_loss(
        self,
        out: dict[str, torch.Tensor],
        anchor: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Keep Stage 1 disentangled streams, stem gates, MuLan, and dynamics anchored during Stage 2."""
        l_stream = cosine_smooth_l1_loss(out["stream_compact"], anchor["stream_compact"].detach())
        l_mulan = cosine_smooth_l1_loss(out["mulan_emb"], anchor["mulan_emb"].detach())
        l_gate = F.mse_loss(out["stem_active"], anchor["stem_active"].detach().clamp(0.0, 1.0))
        l_dyn = F.smooth_l1_loss(out["dynamics_16"], anchor["dynamics_16"].detach(), beta=0.1)
        return l_stream + l_mulan + 0.5 * l_gate + 0.25 * l_dyn

    def forward(
        self,
        out_a: dict[str, torch.Tensor],
        out_b: dict[str, torch.Tensor],
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        anchor_a: dict[str, torch.Tensor] | None = None,
        anchor_b: dict[str, torch.Tensor] | None = None,
        svd_target_a: torch.Tensor | None = None,
        svd_target_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_siglip = self.siglip_loss(
            out_a["cf_emb"],
            out_b["cf_emb"],
            pair_weights=pair_weights,
            artist_a=artist_a,
            artist_b=artist_b,
            y_matrix=y_matrix,
        )
        total = l_siglip
        metrics: dict[str, float] = {"loss_siglip": float(l_siglip.detach().item())}

        # Stage 1 acoustic anchor regularization
        if self.anchor_weight > 0.0 and (anchor_a is not None or anchor_b is not None):
            parts = []
            if anchor_a is not None:
                parts.append(self.acoustic_anchor_loss(out_a, anchor_a))
            if anchor_b is not None:
                parts.append(self.acoustic_anchor_loss(out_b, anchor_b))
            l_anchor = sum(parts) / float(len(parts))
            total = total + self.anchor_weight * l_anchor
            metrics["loss_anchor"] = float(l_anchor.detach().item())
        else:
            metrics["loss_anchor"] = 0.0

        # Optional spectral PureSVD / ELSA macro-anchor
        if (
            self.svd_weight > 0.0
            and "cf_svd" in out_a
            and "cf_svd" in out_b
            and svd_target_a is not None
            and svd_target_b is not None
        ):
            pred_svd = torch.cat([out_a["cf_svd"], out_b["cf_svd"]], dim=0)
            tgt_svd = F.normalize(torch.cat([svd_target_a, svd_target_b], dim=0).float(), dim=-1)
            l_svd = (1.0 - (pred_svd * tgt_svd).sum(dim=-1)).mean()
            total = total + self.svd_weight * l_svd
            metrics["loss_svd"] = float(l_svd.detach().item())
        else:
            metrics["loss_svd"] = 0.0

        metrics["loss_total"] = float(total.detach().item())
        return total, metrics


def stage1_train_step(
    model: EigenRhythmEncoderV1,
    criterion: AMRadioMultiTeacherLoss,
    optimizer: torch.optim.Optimizer,
    audio: torch.Tensor,
    targets: dict[str, torch.Tensor],
    *,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one Stage 1 multi-teacher distillation optimization step."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(audio, return_teacher=True)
    loss, metrics = criterion(out, targets)
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(criterion.parameters()), grad_clip
        )
    optimizer.step()
    return metrics


def stage2_train_step(
    model: EigenRhythmEncoderV1,
    criterion: Stage2SigLIPTasteLoss,
    optimizer: torch.optim.Optimizer,
    audio_a: torch.Tensor,
    audio_b: torch.Tensor,
    *,
    pair_weights: torch.Tensor | None = None,
    artist_a: torch.Tensor | None = None,
    artist_b: torch.Tensor | None = None,
    anchor_model: EigenRhythmEncoderV1 | None = None,
    svd_target_a: torch.Tensor | None = None,
    svd_target_b: torch.Tensor | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one Stage 2 global CF SigLIP alignment step with frozen Stage 1 acoustic anchor."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    need_svd = svd_target_a is not None and svd_target_b is not None
    out_a = model(audio_a, return_teacher=need_svd)
    out_b = model(audio_b, return_teacher=need_svd)

    anchor_a = anchor_b = None
    if anchor_model is not None:
        anchor_model.eval()
        with torch.no_grad():
            anchor_a = anchor_model(audio_a, return_teacher=False)
            anchor_b = anchor_model(audio_b, return_teacher=False)

    loss, metrics = criterion(
        out_a,
        out_b,
        pair_weights=pair_weights,
        artist_a=artist_a,
        artist_b=artist_b,
        anchor_a=anchor_a,
        anchor_b=anchor_b,
        svd_target_a=svd_target_a,
        svd_target_b=svd_target_b,
    )
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(criterion.parameters()), grad_clip
        )
    optimizer.step()
    return metrics
