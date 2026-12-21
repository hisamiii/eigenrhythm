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
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.encoder_v1.model import MRL_CF_DIMS, EigenRhythmEncoderV1, extract_mrl_prefixes

# ---------------------------------------------------------------------------
# 1. Optimization Utilities: WSD (Warmup-Stable-Decay) Scheduler & Model EMA
# ---------------------------------------------------------------------------


def build_adamw_param_groups(
    model: nn.Module,
    criterion: nn.Module | None,
    *,
    lr: float,
    weight_decay: float,
    cautious: bool = False,
) -> list[dict]:
    """Split parameters into weight-decay vs no-decay (excluding 0D/1D tensors, norms, biases, and loss scalars).

    When `cautious=True`, stores `cwd_weight_decay` and sets AdamW's unconditional `weight_decay=0.0`
    so `apply_cautious_weight_decay(opt)` (`arXiv:2510.12402`) applies WD strictly where `grad * param > 0`.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    no_decay_tokens = (
        "bias",
        "norm",
        "ln_",
        "subln",
        "logits",
        "log_vars",
        "logit_scale",
        "logit_bias",
        "gamma_conv",
        "gamma_ffn",
        "tap_gates",
        "fusion_gamma",
        "acoustic_cf_res_gate",
        "emb",
        "queries",
        "prototypes",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim < 2 or any(tok in lname for tok in no_decay_tokens):
            no_decay.append(p)
        else:
            decay.append(p)
    if criterion is not None:
        for p in criterion.parameters():
            if p.requires_grad:
                no_decay.append(p)
    groups: list[dict] = []
    if decay:
        g_dec: dict = {
            "params": decay,
            "lr": float(lr),
            "weight_decay": 0.0 if cautious else float(weight_decay),
        }
        if cautious:
            g_dec["cwd_weight_decay"] = float(weight_decay)
        groups.append(g_dec)
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0, "cwd_weight_decay": 0.0})
    return groups


@torch.no_grad()
def apply_cautious_weight_decay(optimizer: torch.optim.Optimizer) -> None:
    """Cautious Weight Decay (`arXiv:2510.12402`): apply decoupled WD strictly where `grad * param > 0`."""
    for group in optimizer.param_groups:
        wd = float(group.get("cwd_weight_decay", 0.0))
        lr = float(group.get("lr", 0.0))
        if wd <= 0.0 or lr <= 0.0:
            continue
        for p in group["params"]:
            if p.grad is None:
                continue
            mask = (p.grad * p.data) > 0
            p.data.addcmul_(p.data, mask.to(p.dtype), value=-lr * wd)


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
    decay_steps = max(1, round(tot * df))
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


def _smooth_l1_elementary(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    beta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Elementary-op Smooth-L1 implementation (safe on `torch_tpu` and finite-grad on `+-inf`)."""
    diff = (pred - target).abs()
    if beta == 0.0:
        out = diff
    else:
        # Clamp quadratic arg to `beta` so `diff == +inf` yields finite unused-branch grad (`0.0 * finite`)
        # rather than `0.0 * inf = NaN` in backward.
        q = diff.clamp(max=beta)
        out = torch.where(diff < beta, 0.5 * q * q / beta, diff - 0.5 * beta)
    if reduction == "none":
        return out
    if reduction == "sum":
        return out.sum()
    return out.mean()


def safe_smooth_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    beta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Backend-portable Smooth-L1 loss (uses elementary ops on `torch_tpu` where `aten::smooth_l1_loss.out` is missing)."""
    if beta < 0.0:
        raise ValueError(f"smooth_l1_loss beta must be >= 0.0, got {beta}")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Invalid reduction {reduction!r}; expected 'none', 'mean', or 'sum'")
    if pred.device.type == "tpu":
        return _smooth_l1_elementary(pred, target, beta=beta, reduction=reduction)
    return F.smooth_l1_loss(pred, target, reduction=reduction, beta=beta)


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
    l1_l = safe_smooth_l1_loss(p_n * scale_d, t_n * scale_d, reduction="none", beta=0.5).mean(dim=-1)
    per_elem = cosine_weight * cos_l + l1_weight * l1_l

    if mask is not None:
        m = mask.float()
        return (per_elem * m).sum() / m.sum().clamp(min=1.0)
    return per_elem.mean()


def _amp_dev_type(t: torch.Tensor) -> str:
    dt = t.device.type
    if dt in ("cuda", "tpu", "xla"):
        return dt
    return "cpu"


def dispersive_loss(
    emb: torch.Tensor,
    *,
    temperature: float = 0.5,
    same_track_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kaiming He `Dispersive Loss` (`arXiv:2506.09027`): InfoNCE-without-positives batch repulsion in fp32.

    Audit2 P1-2: Optional `same_track_mask` `(B, B)` masks out same-track `c0/c1` mates so dispersive
    repulsion never pushes apart paired chunks of the same track, and optional `valid_mask` `(B,)`
    excludes padded/invalid rows.
    """
    if emb.shape[0] < 2:
        return emb.sum() * 0.0
    with torch.amp.autocast(device_type=_amp_dev_type(emb), enabled=False):
        B = int(emb.shape[0])
        z = F.normalize(emb.float(), dim=-1)
        sim = (z @ z.T) / float(temperature)
        exclude = torch.eye(B, dtype=torch.bool, device=emb.device)
        if same_track_mask is not None:
            exclude = exclude | same_track_mask.to(device=emb.device, dtype=torch.bool)
        if valid_mask is not None:
            vm = valid_mask.to(device=emb.device, dtype=torch.bool)
            exclude = exclude | (~(vm.unsqueeze(1) & vm.unsqueeze(0)))
        active = ~exclude
        n_valid = active.float().sum()
        has_pairs = n_valid >= 1.0
        sim_masked = sim.masked_fill(exclude, -1e4)
        lse = torch.logsumexp(sim_masked.reshape(-1), dim=0) - torch.log(n_valid.clamp(min=1.0))
        return torch.where(has_pairs, lse, emb.new_zeros((), dtype=torch.float32))


def dinov3_gram_anchor_loss(student_stream: torch.Tensor, anchor_stream: torch.Tensor) -> torch.Tensor:
    """`DINOv3` Gram anchoring (`arXiv:2508.10104`): anchor intra-track `(S*K x S*K)` cosine Gram matrix in fp32."""
    with torch.amp.autocast(device_type=_amp_dev_type(student_stream), enabled=False):
        B = student_stream.shape[0]
        s_tok = F.normalize(student_stream.float().reshape(B, -1, student_stream.shape[-1]), dim=-1)
        a_tok = F.normalize(anchor_stream.detach().float().reshape(B, -1, anchor_stream.shape[-1]), dim=-1)
        g_s = torch.bmm(s_tok, s_tok.transpose(1, 2))
        g_a = torch.bmm(a_tok, a_tok.transpose(1, 2))
        return F.mse_loss(g_s, g_a)


def relational_affinity_loss(
    student_emb: torch.Tensor,
    teacher_emb: torch.Tensor,
    *,
    center_teacher: bool = True,
) -> torch.Tensor:
    """Preserve pairwise cosine similarity geometry inside the compact 256-d serving space.

    Centers `teacher_emb` across the batch when `center_teacher=True` and `B >= 4` so anisotropic
    teacher cones (e.g. raw MuQ-MuLan or loudness-dominated OMAR-RQ) do not collapse target affinities.
    Runs strictly outside autocast (P7-15 fix) so `@` matmuls stay exact float32 under bf16 training.
    """
    if student_emb.shape[0] < 2:
        return student_emb.sum() * 0.0
    with torch.amp.autocast(device_type=_amp_dev_type(student_emb), enabled=False):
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
    DEFAULT_TEACHER_WEIGHTS: ClassVar[dict[str, float]] = {
        "mulan": 2.5,
        "clap2": 2.5,
        "mert": 1.6,
        "compact_rel": 1.5,
        "stem_gate": 1.0,
        "dynamics": 0.6,
        "mix_omar": 0.5,
        "stem_omar": 0.5,
    }

    DISPERSION_KEYS = ("mulan", "clap2", "mert", "mix_omar", "stem_omar")

    def __init__(
        self,
        *,
        use_uncertainty_weighting: bool = True,
        teacher_weights: dict[str, float] | None = None,
        init_log_vars: dict[str, float] | None = None,
        log_var_bounds: tuple[float, float] = (-0.7, 1.5),
        compact_rel_mulan_weight: float = 0.80,
        center_relational_teachers: bool = True,
        use_angular_dispersion_norm: bool = True,
        disp_momentum: float = 0.05,
        dispersive_weight: float = 0.03,
    ):
        super().__init__()
        self.use_uncertainty_weighting = bool(use_uncertainty_weighting)
        self.lo, self.hi = float(log_var_bounds[0]), float(log_var_bounds[1])
        self.compact_rel_mulan_weight = float(compact_rel_mulan_weight)
        self.center_relational_teachers = bool(center_relational_teachers)
        self.use_angular_dispersion_norm = bool(use_angular_dispersion_norm)
        self.disp_momentum = float(disp_momentum)
        self.dispersive_weight = float(dispersive_weight)
        self.teacher_weights = {
            k: float((teacher_weights or {}).get(k, self.DEFAULT_TEACHER_WEIGHTS[k]))
            for k in self.TEACHER_KEYS
        }
        init = init_log_vars or {}
        self.log_vars = nn.ParameterDict({
            k: nn.Parameter(torch.tensor(float(init.get(k, 0.0)), dtype=torch.float32))
            for k in self.TEACHER_KEYS
        })
        # C-RADIOv4 (2601.17237): running angular-dispersion EMA per cosine teacher so wide-cone
        # teachers (OMAR-RQ / MERT) never drown out narrow-cone contrastive teachers (CLAP2-L / MuLan).
        for k in self.DISPERSION_KEYS:
            self.register_buffer(f"disp_ema_{k}", torch.tensor(1.0, dtype=torch.float32))

    def _angular_disp_scale(self, key: str, target_tensor: torch.Tensor) -> torch.Tensor:
        buf: torch.Tensor = getattr(self, f"disp_ema_{key}")
        if not self.use_angular_dispersion_norm:
            return buf.new_ones(())
        t_flat = target_tensor.detach().float()
        if t_flat.ndim > 2:
            t_flat = t_flat.reshape(t_flat.shape[0], -1, t_flat.shape[-1]).mean(dim=1)
        B = t_flat.shape[0]
        if B >= 4:
            norms = t_flat.norm(dim=-1)
            valid = norms > 1e-6
            if int(valid.sum().item()) >= 4:
                tv = F.normalize(t_flat[valid], dim=-1)
                nv = tv.shape[0]
                sim = tv @ tv.T
                off_sum = sim.sum() - sim.diagonal().sum()
                mean_cos = off_sum / float(nv * (nv - 1))
                batch_disp = (1.0 - mean_cos).clamp(0.10, 1.50)
                if self.training:
                    m = self.disp_momentum
                    buf.mul_(1.0 - m).add_(m * batch_disp)
                return buf.clamp(0.15, 1.50)
        return buf.clamp(0.15, 1.50)

    def _combine(
        self,
        losses: dict[str, torch.Tensor],
        active_flags: dict[str, torch.Tensor] | None = None,
        *,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total = None
        weights: dict[str, float] = {}
        flags = active_flags or {}
        for k, raw_l in losses.items():
            prior_w = self.teacher_weights.get(k, 1.0)
            act = flags.get(k)
            if self.use_uncertainty_weighting:
                lv = self.log_vars[k].clamp(self.lo, self.hi)
                prec = torch.exp(-lv)
                eff_w = prior_w * prec
                term = eff_w * raw_l + 0.5 * prior_w * (lv - self.lo)
                if act is not None:
                    term = term * act
                    if return_metrics:
                        weights[k] = float((eff_w * act).detach().item())
                elif return_metrics:
                    weights[k] = float(eff_w.detach().item())
            else:
                term = prior_w * raw_l
                if act is not None:
                    term = term * act
                    if return_metrics:
                        weights[k] = float(prior_w * float(act.detach().item()))
                elif return_metrics:
                    weights[k] = float(prior_w)
            total = term if total is None else (total + term)
        assert total is not None
        return total, weights

    def forward(
        self,
        out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        *,
        return_metrics: bool = True,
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

        with torch.amp.autocast(device_type=_amp_dev_type(out["stream_teacher_groups"]), enabled=False):
            return self._forward_fp32(out, targets, return_metrics=return_metrics)

    def _forward_fp32(
        self,
        out: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        *,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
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

        # 2. 4-stem OMAR-RQ distillation (masked strictly by active stems and optional `has_stems`!)
        has_stems_mask = targets.get("has_stems")
        tgt_stems = targets.get("omar_stems")
        tgt_act = targets.get("stem_active")
        active_flags: dict[str, torch.Tensor] = {}
        if tgt_stems is not None and tgt_act is not None:
            tgt_stems = tgt_stems.float()
            tgt_act = tgt_act.float()
            if tgt_act.ndim == 2:
                act_k = tgt_act.unsqueeze(1).expand(B, K, 4)
                act_chunk = tgt_act
            else:
                act_k = tgt_act
                act_chunk = tgt_act.mean(dim=1)

            item_stem_ok = (
                has_stems_mask.to(device=tgt_stems.device, dtype=torch.bool)
                if has_stems_mask is not None
                else torch.ones(B, dtype=torch.bool, device=tgt_stems.device)
            )
            has_any_stem = (item_stem_ok.float().sum() > 0.0).float()
            if tgt_stems.ndim == 4:
                pred_stems = t_grp[:, 1:5].mean(dim=2)
                st_mask = ((act_chunk > 0.1) & item_stem_ok[:, None]).unsqueeze(-1).expand(B, 4, G)
                l_stem = cosine_smooth_l1_loss(pred_stems, tgt_stems, mask=st_mask)
            elif tgt_stems.ndim == 5:
                st_mask = ((act_k.transpose(1, 2) > 0.1) & item_stem_ok[:, None, None]).unsqueeze(-1).expand(B, 4, K, G)
                l_stem = cosine_smooth_l1_loss(t_grp[:, 1:5], tgt_stems, mask=st_mask)
            else:
                pred_stems = t_mean[:, 1:5].mean(dim=2)
                st_mask = (act_chunk > 0.1) & item_stem_ok[:, None]
                l_stem = cosine_smooth_l1_loss(pred_stems, tgt_stems, mask=st_mask)
            has_any_active_stem = (st_mask.float().sum() > 0.0).float()

            # 4. Per-stem, per-token RMS activity gate head (static-shape masked BCE + MSE, XLA & CUDA friendly)
            w_st = item_stem_ok.float()[:, None, None]
            denom_st = (w_st.sum() * float(K * 4)).clamp(min=1.0)
            act_clamped = act_k.clamp(0.0, 1.0)
            bce_gate = (
                F.binary_cross_entropy_with_logits(out["stem_active_logits"], act_clamped, reduction="none") * w_st
            ).sum() / denom_st
            mse_gate = (
                F.mse_loss(out["stem_active"], act_clamped, reduction="none") * w_st
            ).sum() / denom_st
            l_gate = 0.65 * bce_gate + 0.35 * mse_gate
            # Zero out both data term and log_var regularizer when no stem-labeled item is in the batch!
            active_flags["stem_omar"] = has_any_active_stem
            active_flags["stem_gate"] = has_any_stem
        else:
            l_stem = t_grp.sum() * 0.0
            l_gate = out["stem_active"].sum() * 0.0
            zero_flag = t_grp.new_zeros(())
            active_flags["stem_omar"] = zero_flag
            active_flags["stem_gate"] = zero_flag

        # 3. MuQ-MuLan 512-d music-text distillation (prefers pre-whitened target when provided)
        tgt_mulan = targets.get("mulan_whitened", targets["mulan"]).float()
        l_mulan = cosine_smooth_l1_loss(out["mulan_emb"], tgt_mulan)

        # 5. Dynamics (16-d) + optional trajectory (6-d) distillation (supports optional `dynamics_mask`!)
        if "dynamics" in targets and targets["dynamics"] is not None:
            dyn_mask = targets.get("dynamics_mask")
            raw_dyn_l = safe_smooth_l1_loss(out["dynamics_16"], targets["dynamics"].float(), beta=0.1, reduction="none")
            if dyn_mask is not None:
                dm = dyn_mask.to(device=raw_dyn_l.device, dtype=torch.float32)
                if dm.ndim == 1:
                    dm = dm[:, None].expand_as(raw_dyn_l)
                l_dyn = (raw_dyn_l * dm).sum() / dm.sum().clamp(min=1.0)
                active_flags["dynamics"] = (dm.sum() > 0.0).float()
            else:
                l_dyn = raw_dyn_l.mean()
        else:
            l_dyn = out["dynamics_16"].sum() * 0.0
            active_flags["dynamics"] = out["dynamics_16"].new_zeros(())
        if "trajectory" in targets and targets["trajectory"] is not None:
            l_dyn = l_dyn + 0.5 * safe_smooth_l1_loss(out["trajectory"], targets["trajectory"].float(), beta=0.1)

        # 6. Verified teachers: CLAP2-L (512-d whitened serving head `clap2_emb`) & MERT-v1-330M (3 x 1024-d)
        tgt_clap2 = targets.get("clap2_whitened", targets.get("clap2"))
        clap2_pred = out.get("clap2_emb", out.get("clap2_teacher"))
        has_clap2 = tgt_clap2 is not None and clap2_pred is not None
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

        # C-RADIOv4 (2601.17237): normalize each cosine teacher loss by its running angular dispersion sigma^(k)
        l_mix_n = l_mix / self._angular_disp_scale("mix_omar", mix_teacher_pool)
        l_stem_n = (
            l_stem / self._angular_disp_scale("stem_omar", tgt_stems)
            if (tgt_stems is not None and tgt_act is not None)
            else l_stem
        )
        l_mulan_n = l_mulan / self._angular_disp_scale("mulan", tgt_mulan)

        losses: dict[str, torch.Tensor] = {
            "mix_omar": l_mix_n,
            "stem_omar": l_stem_n,
            "mulan": l_mulan_n,
            "stem_gate": l_gate,
            "dynamics": l_dyn,
            "compact_rel": l_rel,
        }
        if has_clap2:
            c2_tgt_f = tgt_clap2.float()
            losses["clap2"] = cosine_smooth_l1_loss(clap2_pred, c2_tgt_f) / self._angular_disp_scale("clap2", c2_tgt_f)
        if has_mert:
            tm = tgt_mert.float()
            raw_mert = (
                cosine_smooth_l1_loss(out["mert_teacher_groups"], tm)
                if tm.ndim == 3
                else cosine_smooth_l1_loss(out["mert_teacher_groups"].mean(dim=1), tm)
            )
            losses["mert"] = raw_mert / self._angular_disp_scale("mert", tm)

        total, weights = self._combine(losses, active_flags=active_flags, return_metrics=return_metrics)
        # Kaiming He Dispersive Loss (2506.09027): gentle student-space repulsion preventing cone collapse
        l_disp = out["mulan_emb"].new_zeros(())
        if self.dispersive_weight > 0.0 and B >= 4:
            disp_parts = [dispersive_loss(compact_mix_pool), dispersive_loss(out["mulan_emb"])]
            if has_clap2 and clap2_pred is not None:
                disp_parts.append(dispersive_loss(clap2_pred))
            l_disp = sum(disp_parts) / float(len(disp_parts))
            total = total + self.dispersive_weight * l_disp

        if not return_metrics:
            return total, {}
        metrics = {f"loss_{k}": float(v.detach().item()) for k, v in losses.items()}
        metrics["loss_dispersive"] = float(l_disp.detach().item())
        for k in self.TEACHER_KEYS:
            if k in weights:
                metrics[f"weight_{k}"] = weights[k]
            else:
                metrics[f"weight_{k}"] = 0.0
        metrics["loss_total"] = float(total.detach().item())
        return total, metrics


def recommended_siglip_init_bias(batch_size: int) -> float:
    """Batch-size-calibrated SigLIP initial bias `-ln(max(B, 16))` (Audit #6 P0-12).

    Prevents `(B - 1) * sigmoid(init_bias)` from drifting linearly with batch size `B`.
    """
    return -math.log(float(max(int(batch_size), 16)))


class Stage2SigLIPTasteLoss(nn.Module):
    """Stage 2 Global ListenBrainz SigLIP 2 Taste Alignment + MRL `[64, 128, 256]` + Acoustic Anchor.

    Combines:
      1. Properly normalized SigLIP 2 (`sum / B`, zero `+log(B)` bias distortion, FM-10 fix) over
         Matryoshka (`MRL`) nested `[64, 128, 256]` L2-normalized prefixes with **per-prefix**
         learnable `(logit_scale_d, logit_bias_d)` (fixing 4x cosine variance mismatch between
         d=64 and d=256), strict binary targets `y = 1.0` weighted by `pair_weights` (P7-02 fix),
         same-artist & same-node off-diagonal masking (P7-12 fix), and explicit negative-RDLAE
         (`B_ij < 0`) hard-negative weighting (FM-1 fix).
      2. Optional spectral PureSVD / ELSA macro-scene cosine anchor (`cf_svd` vs `svd_targets`).
      3. Stage 1 acoustic anchor regularization over `stream_compact`, `stem_active`, `mulan_emb`,
         `clap2_emb`, and `dynamics_16`.
    """

    def __init__(
        self,
        *,
        init_scale: float = 10.0,
        init_bias: float | None = -4.0,
        target_batch_size: int | None = None,
        min_logit_scale: float = 1.0,
        max_logit_scale: float = 40.0,
        siglip_weight: float = 1.0,
        hard_neg_weight: float = 2.5,
        anchor_weight: float = 1.0,
        gram_anchor_weight: float = 0.50,
        dispersive_weight: float = 0.03,
        falcon_thresh: float = 0.55,
        falcon_alpha: float = 0.80,
        falcon_z_thresh: float | None = None,
        falcon_z_max: float = 6.0,
        svd_weight: float = 0.25,
        mrl_dims: tuple[int, ...] = MRL_CF_DIMS,
        mrl_weights: tuple[float, ...] | None = None,
    ):
        super().__init__()
        if not math.isfinite(float(min_logit_scale)) or float(min_logit_scale) <= 0.0:
            raise ValueError(f"min_logit_scale must be finite and > 0.0, got {min_logit_scale}")
        if not math.isfinite(float(max_logit_scale)) or float(max_logit_scale) < float(min_logit_scale):
            raise ValueError(
                f"max_logit_scale ({max_logit_scale}) must be finite and >= min_logit_scale ({min_logit_scale})"
            )
        if not math.isfinite(float(siglip_weight)) or float(siglip_weight) < 0.0:
            raise ValueError(f"siglip_weight must be finite and >= 0.0, got {siglip_weight}")
        self.min_logit_scale = float(min_logit_scale)
        self.max_logit_scale = float(max_logit_scale)
        self.siglip_weight = float(siglip_weight)
        eff_init_scale = max(float(init_scale), self.min_logit_scale)
        if target_batch_size is not None:
            eff_init_bias = recommended_siglip_init_bias(int(target_batch_size))
        elif init_bias is None:
            eff_init_bias = -4.0
        else:
            eff_init_bias = float(init_bias)
        self.mrl_dims = tuple(int(d) for d in mrl_dims)
        # Per-MRL-prefix temperature & bias (FM-10 fix: d=64 has 4x higher random cosine variance than d=256)
        self.logit_scale_by_dim = nn.ParameterDict({
            str(d): nn.Parameter(torch.tensor(math.log(eff_init_scale), dtype=torch.float32))
            for d in self.mrl_dims
        })
        self.logit_bias_by_dim = nn.ParameterDict({
            str(d): nn.Parameter(torch.tensor(eff_init_bias, dtype=torch.float32))
            for d in self.mrl_dims
        })
        # Fallback parameters for non-MRL dimensions (e.g., direct siglip_loss calls with arbitrary D)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(eff_init_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(eff_init_bias, dtype=torch.float32))
        self.hard_neg_weight = float(hard_neg_weight)
        self.anchor_weight = float(anchor_weight)
        self.gram_anchor_weight = float(gram_anchor_weight)
        self.dispersive_weight = float(dispersive_weight)
        self.falcon_thresh = float(falcon_thresh)
        self.falcon_alpha = float(falcon_alpha)
        self.falcon_z_thresh: float | None = None if falcon_z_thresh is None else float(falcon_z_thresh)
        self.falcon_z_max = float(falcon_z_max)
        self.svd_weight = float(svd_weight)
        if mrl_weights is None:
            raw_w = [1.0 for _ in self.mrl_dims]
        else:
            if len(mrl_weights) != len(self.mrl_dims):
                raise ValueError("mrl_weights must match length of mrl_dims")
            raw_w = [float(w) for w in mrl_weights]
        w_sum = sum(raw_w) or 1.0
        self.mrl_weights = tuple(w / w_sum for w in raw_w)

    def _get_scale_bias(self, dim: int, dim_key: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        key = dim_key if dim_key is not None else str(int(dim))
        if key in self.logit_scale_by_dim:
            return self.logit_scale_by_dim[key], self.logit_bias_by_dim[key]
        return self.logit_scale, self.logit_bias

    def compute_falcon_keep_weights(
        self,
        asim: torch.Tensor,
        off_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute FALCON false-negative retention weights (`fn_keep in [0.15, 1.0]`).

        When `self.falcon_z_thresh is not None`, uses whitened-scale-aware batch off-diagonal
        statistics `(mu, sigma)` so ZCA-whitened / dispersive embeddings (`cos ~ 0.00 +/- 0.044`,
        acoustic twins `~0.20-0.45`) activate FALCON cleanly while capping thresholds at
        `self.falcon_thresh` / `1.0` for unwhitened embeddings (pure reductions: 0 Dynamo breaks).
        """
        asim_f = asim.detach().float()
        if self.falcon_z_thresh is not None:
            m_f = off_mask.to(device=asim_f.device, dtype=torch.float32)
            denom = m_f.sum().clamp(min=1.0)
            mu = (asim_f * m_f).sum() / denom
            var = (((asim_f - mu).pow(2)) * m_f).sum() / denom
            sigma = var.clamp(min=0.0).sqrt()
            has_spread = sigma > 1e-4
            fixed_lo = asim_f.new_tensor(self.falcon_thresh)
            one_t = asim_f.new_tensor(1.0)
            z_lo = mu + float(self.falcon_z_thresh) * sigma
            z_hi = mu + float(max(self.falcon_z_max, self.falcon_z_thresh + 0.5)) * sigma
            eff_lo = torch.where(has_spread, torch.minimum(fixed_lo, z_lo), fixed_lo)
            eff_hi = torch.where(
                has_spread,
                torch.minimum(one_t, torch.maximum(z_hi, eff_lo + 0.05)),
                one_t,
            )
            span = (eff_hi - eff_lo).clamp(min=1e-4)
            excess = ((asim_f - eff_lo) / span).clamp(0.0, 1.0)
        else:
            excess = ((asim_f - self.falcon_thresh) / max(1.0 - self.falcon_thresh, 1e-4)).clamp(0.0, 1.0)
        return (1.0 - self.falcon_alpha * excess).clamp(min=0.15)

    def siglip_loss(
        self,
        za: torch.Tensor,
        zb: torch.Tensor,
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        audio_sim_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        dim_key: str | None = None,
    ) -> torch.Tensor:
        """Normalized SigLIP 2 binary loss (`sum / n_pos`) on L2-normalized `(B, D)` batch pairs.

        Fixes both P7-02 (binary `y = 1.0` on positives weighted by `pair_weights`) and FM-10
        (standard SigLIP 2 `/ n_pos` normalization eliminating the `+log(B)` split-mean bias shift,
        per-MRL-prefix `(scale_d, bias_d)`, and explicit negative-RDLAE hard-negative weighting).
        """
        B = za.shape[0]
        device = za.device
        with torch.amp.autocast(device_type=_amp_dev_type(za), enabled=False):
            za_n = F.normalize(za.float(), dim=-1)
            zb_n = F.normalize(zb.float(), dim=-1)

            scale_p, bias_p = self._get_scale_bias(za.shape[-1], dim_key=dim_key)
            scale = scale_p.float().exp().clamp(self.min_logit_scale, self.max_logit_scale)
            sim = za_n @ zb_n.T  # (B, B) strictly fp32 (P7-15 fix!)
            logits = scale * sim + bias_p.float()

            eye = torch.eye(B, dtype=torch.bool, device=device)
            weight_mat = torch.ones((B, B), dtype=torch.float32, device=device)
            if y_matrix is not None:
                y_raw = y_matrix.to(device=device, dtype=torch.float32)
                y = (y_raw > 0.0).float()
                pos_raw = y_raw.clamp(0.15, 1.0)
                pos_mean = (pos_raw * y).sum() / y.sum().clamp(min=1.0)
                pos_norm = pos_raw / pos_mean.clamp(min=1e-4)
                weight_mat = torch.where(y_raw > 0.0, pos_norm, weight_mat)
            else:
                y = eye.float()
                if pair_weights is not None:
                    # P7-14 fix: mean-normalize positive weights to 1.0 so relative confidence is preserved
                    # without down-weighting all positives vs 1.0 negatives (preventing -0.887 bias shift!).
                    pw = pair_weights.to(device=device, dtype=torch.float32).clamp(0.15, 1.0)
                    pw = pw / pw.mean().clamp(min=1e-4)
                    weight_mat = torch.where(eye, pw.unsqueeze(1), weight_mat)

            # FM-1: Upweight explicit negative RDLAE conditional-precision edges (B_ij < 0) as hard negatives
            is_explicit_hard_neg = torch.zeros((B, B), dtype=torch.bool, device=device)
            if neg_weight_matrix is not None and self.hard_neg_weight > 1.0:
                nw = neg_weight_matrix.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                is_explicit_hard_neg = nw > 0.0
                neg_boost = 1.0 + (self.hard_neg_weight - 1.0) * nw
                weight_mat = torch.where(y <= 0.0, weight_mat * neg_boost, weight_mat)

            # A27 FALCON (2505.11192): soft-downweight unlabeled high-audio-cosine false negatives,
            # STRICTLY excluding explicit B_ij < 0 hard negatives (so listener-separated acoustic twins keep full weight!).
            if audio_sim_matrix is not None and self.falcon_alpha > 0.0:
                asim = audio_sim_matrix.to(device=device, dtype=torch.float32)
                off_neg_mask = (y <= 0.0) & (~eye)
                fn_keep = self.compute_falcon_keep_weights(asim, off_neg_mask)
                apply_fn = off_neg_mask & (~is_explicit_hard_neg)
                weight_mat = torch.where(apply_fn, weight_mat * fn_keep, weight_mat)

            ignore = torch.zeros((B, B), dtype=torch.bool, device=device)
            if artist_a is not None and artist_b is not None:
                aa = artist_a.to(device)
                ab = artist_b.to(device)
                same_art = aa.unsqueeze(1) == ab.unsqueeze(0)
                ignore = ignore | (same_art & (~eye) & (y <= 0.0))
            if idx_a is not None and idx_b is not None:
                ia = idx_a.to(device)
                ib = idx_b.to(device)
                same_node = (
                    (ia.unsqueeze(1) == ia.unsqueeze(0))
                    | (ib.unsqueeze(1) == ib.unsqueeze(0))
                    | (ia.unsqueeze(1) == ib.unsqueeze(0))
                )
                ignore = ignore | (same_node & (~eye) & (y <= 0.0))
            if extra_ignore_mask is not None:
                ignore = ignore | (extra_ignore_mask.to(device=device, dtype=torch.bool) & (~eye) & (y <= 0.0))

            valid_f = (~ignore).float()
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            # Standard normalized SigLIP 2 formulation: sum over all valid (B x B) pairs divided by n_pos (= B)
            n_pos = ((~ignore) & (y > 0.0)).float().sum().clamp(min=1.0)
            return (bce * weight_mat * valid_f).sum() / n_pos

    def mrl_siglip_loss(
        self,
        za_full: torch.Tensor,
        zb_full: torch.Tensor,
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        audio_sim_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Matryoshka (`MRL`) nested `[64, 128, 256]` L2-normalized prefix SigLIP 2 loss."""
        pa = extract_mrl_prefixes(za_full, self.mrl_dims)
        pb = extract_mrl_prefixes(zb_full, self.mrl_dims)
        if not pa:
            l0 = self.siglip_loss(
                za_full,
                zb_full,
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                audio_sim_matrix=audio_sim_matrix,
                extra_ignore_mask=extra_ignore_mask,
            )
            return l0, ({f"loss_siglip_d{za_full.shape[-1]}": float(l0.detach().item())} if return_metrics else {})

        total = None
        w_acc = 0.0
        per_dim: dict[str, float] = {}
        for d, w in zip(self.mrl_dims, self.mrl_weights):
            if d not in pa:
                continue
            ld = self.siglip_loss(
                pa[d],
                pb[d],
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                audio_sim_matrix=audio_sim_matrix,
                extra_ignore_mask=extra_ignore_mask,
                dim_key=str(d),
            )
            if return_metrics:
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
        """Keep Stage 1 disentangled streams (coordinate + DINOv3 Gram), stem gates, MuLan, CLAP2, and dynamics anchored."""
        l_stream = cosine_smooth_l1_loss(out["stream_compact"], anchor["stream_compact"].detach())
        l_mulan = cosine_smooth_l1_loss(out["mulan_emb"], anchor["mulan_emb"].detach())
        l_gate = F.mse_loss(out["stem_active"].float(), anchor["stem_active"].detach().float().clamp(0.0, 1.0))
        l_dyn = safe_smooth_l1_loss(out["dynamics_16"].float(), anchor["dynamics_16"].detach().float(), beta=0.1)
        total = l_stream + l_mulan + 0.5 * l_gate + 0.25 * l_dyn
        if self.gram_anchor_weight > 0.0:
            # DINOv3 (2508.10104): preserve intra-track (30x30) stream/time cosine Gram matrix during Stage-2 CF alignment!
            total = total + self.gram_anchor_weight * dinov3_gram_anchor_loss(
                out["stream_compact"], anchor["stream_compact"]
            )
        if "clap2_emb" in out and "clap2_emb" in anchor:
            total = total + cosine_smooth_l1_loss(out["clap2_emb"], anchor["clap2_emb"].detach())
        return total

    def forward(
        self,
        out_a: dict[str, torch.Tensor],
        out_b: dict[str, torch.Tensor],
        *,
        pair_weights: torch.Tensor | None = None,
        artist_a: torch.Tensor | None = None,
        artist_b: torch.Tensor | None = None,
        idx_a: torch.Tensor | None = None,
        idx_b: torch.Tensor | None = None,
        y_matrix: torch.Tensor | None = None,
        neg_weight_matrix: torch.Tensor | None = None,
        audio_sim_matrix: torch.Tensor | None = None,
        extra_ignore_mask: torch.Tensor | None = None,
        anchor_a: dict[str, torch.Tensor] | None = None,
        anchor_b: dict[str, torch.Tensor] | None = None,
        svd_target_a: torch.Tensor | None = None,
        svd_target_b: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Auto-compute frozen Stage-1 acoustic similarity matrix for FALCON FN downweighting when anchor_a/b provided
        if audio_sim_matrix is None and self.falcon_alpha > 0.0 and anchor_a is not None and anchor_b is not None:
            with torch.no_grad(), torch.amp.autocast(device_type=_amp_dev_type(out_a["cf_emb"]), enabled=False):
                mu_a = F.normalize(anchor_a["mulan_emb"].float(), dim=-1)
                mu_b = F.normalize(anchor_b["mulan_emb"].float(), dim=-1)
                if "clap2_emb" in anchor_a and "clap2_emb" in anchor_b:
                    c2_a = F.normalize(anchor_a["clap2_emb"].float(), dim=-1)
                    c2_b = F.normalize(anchor_b["clap2_emb"].float(), dim=-1)
                    audio_sim_matrix = 0.5 * (mu_a @ mu_b.T + c2_a @ c2_b.T)
                else:
                    audio_sim_matrix = mu_a @ mu_b.T

        if self.siglip_weight > 0.0:
            l_siglip, mrl_metrics = self.mrl_siglip_loss(
                out_a["cf_emb"],
                out_b["cf_emb"],
                pair_weights=pair_weights,
                artist_a=artist_a,
                artist_b=artist_b,
                idx_a=idx_a,
                idx_b=idx_b,
                y_matrix=y_matrix,
                neg_weight_matrix=neg_weight_matrix,
                audio_sim_matrix=audio_sim_matrix,
                extra_ignore_mask=extra_ignore_mask,
                return_metrics=return_metrics,
            )
            total = self.siglip_weight * l_siglip
            metrics: dict[str, float] = (
                {"loss_siglip": float(l_siglip.detach().item()), **mrl_metrics} if return_metrics else {}
            )
        else:
            total = out_a["cf_emb"].new_zeros((), dtype=torch.float32)
            metrics = {"loss_siglip": 0.0} if return_metrics else {}

        # Kaiming He Dispersive Loss (2506.09027) on Stage-2 CF embeddings
        if self.dispersive_weight > 0.0 and out_a["cf_emb"].shape[0] >= 4:
            l_disp = 0.5 * (dispersive_loss(out_a["cf_emb"]) + dispersive_loss(out_b["cf_emb"]))
            total = total + self.dispersive_weight * l_disp
            if return_metrics:
                metrics["loss_dispersive"] = float(l_disp.detach().item())
        elif return_metrics:
            metrics["loss_dispersive"] = 0.0

        # Stage 1 acoustic anchor regularization
        if self.anchor_weight > 0.0 and (anchor_a is not None or anchor_b is not None):
            parts = []
            if anchor_a is not None:
                parts.append(self.acoustic_anchor_loss(out_a, anchor_a))
            if anchor_b is not None:
                parts.append(self.acoustic_anchor_loss(out_b, anchor_b))
            l_anchor = sum(parts) / float(len(parts))
            total = total + self.anchor_weight * l_anchor
            if return_metrics:
                metrics["loss_anchor"] = float(l_anchor.detach().item())
        elif return_metrics:
            metrics["loss_anchor"] = 0.0

        # Optional spectral PureSVD / ELSA macro-anchor (P7-17 fix: strictly mask zero-norm missing-SVD rows!)
        if (
            self.svd_weight > 0.0
            and "cf_svd" in out_a
            and "cf_svd" in out_b
            and svd_target_a is not None
            and svd_target_b is not None
        ):
            pred_svd = F.normalize(torch.cat([out_a["cf_svd"], out_b["cf_svd"]], dim=0).float(), dim=-1)
            tgt_raw = torch.cat([svd_target_a, svd_target_b], dim=0).float()
            valid_f = (tgt_raw.norm(dim=-1) > 1e-6).float()
            tgt_svd = F.normalize(tgt_raw, dim=-1)
            per_item = 1.0 - (pred_svd * tgt_svd).sum(dim=-1)
            l_svd = (per_item * valid_f).sum() / valid_f.sum().clamp(min=1.0)
            total = total + self.svd_weight * l_svd
            if return_metrics:
                metrics["loss_svd"] = float(l_svd.detach().item())
        elif return_metrics:
            metrics["loss_svd"] = 0.0

        if return_metrics:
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
    idx_a: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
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
        idx_a=idx_a,
        idx_b=idx_b,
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
