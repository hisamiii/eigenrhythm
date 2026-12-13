"""Two-Stage Training & Distillation Pipeline for EigenRhythmEncoderV1 (v1.1).

Stage 1 (`AM-RADIO`-style Verified Multi-Teacher Distillation):
  - Verified Phase 6f->7 teacher ensemble (NO `CLAP-music`, NO `Meta Audiobox Aesthetics`):
      1. `MuQ-MuLan` (`512-d`, whitened) -> serving head `mulan_emb`
      2. `CLAP2-L` (`laion/clap2-large-audioxl-s1B`, `512-d` whitened `drop_pc1=True, power=0.50`)
         -> Stage 1 head `clap2_teacher`
      3. `MERT-v1-330M` (`3` layer groups x `1024-d`) -> Stage 1 head `mert_teacher_groups`
      4. Loudness-clean `OMAR-RQ` full-mix (`K=6 x G=3 x 1024`) + `HTDemucs` 4-stems (strictly
         masked by ground-truth `stem_active`)
      5. Ground-truth `HTDemucs` stem RMS activity gates (`0.65 * BCE + 0.35 * MSE`)
      6. 16-d dynamics + 6-d universal structural trajectory scalars (`Smooth-L1`)
      7. Compact-space relational geometry preservation (prioritizing `MuQ-MuLan` + `CLAP2-L` +
         whitened `OMAR-RQ`)
  - Per-teacher homoscedastic uncertainty weighting (`exp(-s_i) * L_i + 0.5*(s_i - lo)`, clamped).

Stage 2 (End-to-End Global `ListenBrainz` `SigLIP` Taste Alignment + MRL `[64, 128, 256]` + Anchor):
  - Matryoshka (`MRL`) nested `[64, 128, 256]` L2-normalized prefix `SigLIP` supervision on `cf_emb`
    so downstream catalogs can index 64-d INT8 embeddings cleanly (`~64 MB / 1M tracks`).
  - Optional spectral PureSVD / ELSA macro-scene cosine anchor (`cf_svd` head).
  - Stage 1 acoustic anchor regularization on `stream_compact`, `stem_active`, `mulan_emb`, and
    `dynamics_16`.

Optimization (`AdamW + WSD + EMA`):
  - `build_wsd_lr_lambda` / `build_wsd_scheduler`: Warmup-Stable-Decay LR schedule enabling clean
    anytime interruptible Colab checkpoints (replacing speculative `SF-NorMuon`).
  - `ModelEMA`: Exponential Moving Average shadow weights for smooth distillation & serving parity.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.model import MRL_CF_DIMS, EigenRhythmEncoderV1, extract_mrl_prefixes


# ---------------------------------------------------------------------------
# 1. Optimization Utilities: WSD (Warmup-Stable-Decay) Scheduler & Model EMA
# ---------------------------------------------------------------------------


def build_wsd_lr_lambda(
    warmup_steps: int,
    total_steps: int,
    *,
    decay_frac: float = 0.15,
    min_lr_ratio: float = 0.05,
) -> Callable[[int], float]:
    """Warmup-Stable-Decay (WSD) LR multiplier schedule for anytime-interruptible Colab training.

    Phases over `[0, total_steps]`:
      1. Warmup `[0, warmup_steps)`: linear ramp `1/warmup -> 1.0`
      2. Stable `[warmup_steps, decay_start)`: constant `1.0` (optimal anytime checkpoint plateau)
      3. Decay `[decay_start, total_steps]`: smooth cosine decay `1.0 -> min_lr_ratio`
    """
    warm = max(1, int(warmup_steps))
    tot = max(warm + 1, int(total_steps))
    df = min(0.5, max(0.01, float(decay_frac)))
    min_r = min(1.0, max(0.0, float(min_lr_ratio)))
    decay_steps = max(1, int(round(tot * df)))
    decay_start = max(warm, tot - decay_steps)

    def _lr_mult(step: int) -> float:
        s = max(0, int(step))
        if s < warm:
            return float(s + 1) / float(warm)
        if s < decay_start:
            return 1.0
        prog = min(1.0, float(s - decay_start) / float(max(1, tot - decay_start)))
        return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _lr_mult


def build_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    decay_frac: float = 0.15,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a `LambdaLR` implementing Warmup-Stable-Decay (WSD)."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_wsd_lr_lambda(
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            decay_frac=decay_frac,
            min_lr_ratio=min_lr_ratio,
        ),
    )


class ModelEMA:
    """Exponential Moving Average (EMA) weight tracker with warmup-adjusted decay."""

    def __init__(self, model: nn.Module, *, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if isinstance(v, torch.Tensor)
        }

    def current_decay(self) -> float:
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.num_updates += 1
        d = self.current_decay()
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
                continue
            src = v.detach()
            dst = self.shadow[k]
            if dst.device != src.device:
                dst = dst.to(src.device)
                self.shadow[k] = dst
            if src.is_floating_point():
                dst.mul_(d).add_(src, alpha=1.0 - d)
            else:
                dst.copy_(src)
        return d

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=False)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {k: copy.deepcopy(v) for k, v in state.get("shadow", {}).items()}


# ---------------------------------------------------------------------------
# 2. Distillation & Relational Losses
# ---------------------------------------------------------------------------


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
    """Prior-calibrated uncertainty-weighted AM-RADIO multi-teacher distillation loss (v1.1).

    Verified Stage 1 teacher set (`MuQ-MuLan` + `CLAP2-L` + `MERT-v1-330M` + loudness-clean `OMAR-RQ`
    mix & 4-stems). `CLAP-music` and `Meta Audiobox Aesthetics` are permanently excluded.
    """

    TEACHER_KEYS = (
        "mix_omar",
        "stem_omar",
        "mulan",
        "clap2",
        "mert",
        "stem_gate",
        "dynamics",
        "compact_rel",
    )
    DEFAULT_TEACHER_WEIGHTS: dict[str, float] = {
        "mulan": 2.5,
        "clap2": 2.5,
        "mert": 1.6,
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
        """Compute Stage 1 multi-teacher distillation loss over verified v1.1 teachers.

        Expected keys in `targets` (all float/bool tensors matching batch `B`):
          - `omar_mix`: `(B, K=6, G=3, 1024)` or `(B, K=6, 1024)` (loudness-clean)
          - `omar_stems`: `(B, 4, G=3, 1024)` or `(B, 4, K=6, G=3, 1024)`
          - `stem_active`: `(B, 4)` or `(B, K=6, 4)` float/bool ground-truth RMS activity gates
          - `mulan` (or `mulan_whitened`): `(B, 512)`
          - `clap2` (or `clap2_whitened`, optional for legacy callers): `(B, 512)` whitened CLAP2-L
          - `mert` (optional for legacy callers): `(B, 3, 1024)` or `(B, 1024)` MERT-v1-330M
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
        tgt_act = targets["stem_active"].float()
        if tgt_act.ndim == 2:
            act_k = tgt_act.unsqueeze(1).expand(B, K, 4)
            act_chunk = tgt_act
        else:
            act_k = tgt_act
            act_chunk = tgt_act.mean(dim=1)

        if tgt_stems.ndim == 4:
            pred_stems = t_grp[:, 1:5].mean(dim=2)
            st_mask = (act_chunk > 0.1).unsqueeze(-1).expand(B, 4, G)
            l_stem = cosine_smooth_l1_loss(pred_stems, tgt_stems, mask=st_mask)
        elif tgt_stems.ndim == 5:
            st_mask = (act_k.transpose(1, 2) > 0.1).unsqueeze(-1).expand(B, 4, K, G)
            l_stem = cosine_smooth_l1_loss(t_grp[:, 1:5], tgt_stems, mask=st_mask)
        else:
            pred_stems = t_mean[:, 1:5].mean(dim=2)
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

        # 6. Verified Phase 6f-probes teachers: CLAP2-L (512-d whitened) & MERT-v1-330M (3 x 1024-d)
        tgt_clap2 = targets.get("clap2_whitened", targets.get("clap2"))
        has_clap2 = tgt_clap2 is not None and "clap2_teacher" in out
        tgt_mert = targets.get("mert")
        has_mert = tgt_mert is not None and "mert_teacher_groups" in out

        # 7. Compact 256-d relational geometry preservation against semantic teachers + OMAR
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
        rel_parts = [w_mu * F.normalize(mu_rel, dim=-1), w_om * F.normalize(om_rel, dim=-1)]
        if has_clap2:
            c2_rel = tgt_clap2.float()
            if self.center_relational_teachers and B >= 4:
                c2_rel = c2_rel - c2_rel.mean(dim=0, keepdim=True)
            rel_parts.append(0.65 * F.normalize(c2_rel, dim=-1))
        fused_teacher_pool = torch.cat(rel_parts, dim=-1)
        l_rel = relational_affinity_loss(compact_mix_pool, fused_teacher_pool, center_teacher=False)

        losses: dict[str, torch.Tensor] = {
            "mix_omar": l_mix,
            "stem_omar": l_stem,
            "mulan": l_mulan,
            "stem_gate": l_gate,
            "dynamics": l_dyn,
            "compact_rel": l_rel,
        }
        if has_clap2:
            losses["clap2"] = cosine_smooth_l1_loss(out["clap2_teacher"], tgt_clap2.float())
        if has_mert:
            tm = tgt_mert.float()
            if tm.ndim == 3:
                losses["mert"] = cosine_smooth_l1_loss(out["mert_teacher_groups"], tm)
            else:
                losses["mert"] = cosine_smooth_l1_loss(out["mert_teacher_groups"].mean(dim=1), tm)

        total, weights = self._combine(losses)
        metrics = {f"loss_{k}": float(v.detach().item()) for k, v in losses.items()}
        for k in self.TEACHER_KEYS:
            if k in weights:
                metrics[f"weight_{k}"] = weights[k]
            else:
                metrics[f"weight_{k}"] = 0.0
        metrics["loss_total"] = float(total.detach().item())
        return total, metrics


class Stage2SigLIPTasteLoss(nn.Module):
    """Stage 2 Global ListenBrainz SigLIP Taste Alignment + MRL `[64, 128, 256]` + Acoustic Anchor.

    Combines:
      1. Matryoshka (`MRL`) nested `[64, 128, 256]` L2-normalized prefix graded pairwise SigLIP loss
         (`arXiv:2303.15343`) over `(cf_emb_a[:d], cf_emb_b[:d])` with same-artist off-diagonal masking.
      2. Optional spectral PureSVD / ELSA macro-scene cosine anchor (`cf_svd` vs `svd_targets`).
      3. Stage 1 acoustic anchor regularization over `stream_compact`, `stem_active`, `mulan_emb`,
         and `dynamics_16`.
    """

    def __init__(
        self,
        *,
        init_scale: float = 12.0,
        init_bias: float = -2.0,
        anchor_weight: float = 1.0,
        svd_weight: float = 0.25,
        mrl_dims: tuple[int, ...] = MRL_CF_DIMS,
        mrl_weights: tuple[float, ...] | None = None,
    ):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))
        self.anchor_weight = float(anchor_weight)
        self.svd_weight = float(svd_weight)
        self.mrl_dims = tuple(int(d) for d in mrl_dims)
        if mrl_weights is None:
            raw_w = [1.0 for _ in self.mrl_dims]
        else:
            if len(mrl_weights) != len(self.mrl_dims):
                raise ValueError("mrl_weights must match length of mrl_dims")
            raw_w = [float(w) for w in mrl_weights]
        w_sum = sum(raw_w) or 1.0
        self.mrl_weights = tuple(w / w_sum for w in raw_w)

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

    def mrl_siglip_loss(
        self,
        za_full: torch.Tensor,
        zb_full: torch.Tensor,
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Matryoshka (`MRL`) nested `[64, 128, 256]` L2-normalized prefix SigLIP loss."""
        pa = extract_mrl_prefixes(za_full, self.mrl_dims)
        pb = extract_mrl_prefixes(zb_full, self.mrl_dims)
        if not pa:
            l0 = self.siglip_loss(
                za_full, zb_full, pair_weights=pair_weights, artist_a=artist_a, artist_b=artist_b, y_matrix=y_matrix
            )
            return l0, {f"loss_siglip_d{za_full.shape[-1]}": float(l0.detach().item())}

        total = None
        w_acc = 0.0
        per_dim: dict[str, float] = {}
        for d, w in zip(self.mrl_dims, self.mrl_weights):
            if d not in pa:
                continue
            ld = self.siglip_loss(
                pa[d], pb[d], pair_weights=pair_weights, artist_a=artist_a, artist_b=artist_b, y_matrix=y_matrix
            )
            per_dim[f"loss_siglip_d{d}"] = float(ld.detach().item())
            total = (w * ld) if total is None else (total + w * ld)
            w_acc += w
        assert total is not None
        return total / max(w_acc, 1e-8), per_dim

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
        l_siglip, mrl_metrics = self.mrl_siglip_loss(
            out_a["cf_emb"],
            out_b["cf_emb"],
            pair_weights=pair_weights,
            artist_a=artist_a,
            artist_b=artist_b,
            y_matrix=y_matrix,
        )
        total = l_siglip
        metrics: dict[str, float] = {"loss_siglip": float(l_siglip.detach().item()), **mrl_metrics}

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
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: ModelEMA | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one Stage 1 multi-teacher distillation optimization step (with optional WSD + EMA)."""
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
    if scheduler is not None:
        scheduler.step()
    if ema is not None:
        metrics["ema_decay"] = float(ema.update(model))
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
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ema: ModelEMA | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one Stage 2 global CF SigLIP + MRL alignment step (with optional WSD + EMA)."""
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
    if scheduler is not None:
        scheduler.step()
    if ema is not None:
        metrics["ema_decay"] = float(ema.update(model))
    return metrics
