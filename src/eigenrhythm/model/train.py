"""training: graded repeat-intensity & skip-ratio bradley-terry ranking + residual anchor over
calibrated frozen prototype cosine + multi-aspect section pooling, for each member of a 5-member
deep ensemble. runs on cpu in minutes (rocm optional)."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eigenrhythm.config import Config
from eigenrhythm.device import autocast_ctx, resolve_device
from eigenrhythm.model.data import EmbeddingStore, SplitLabels, build_universe, load_store, make_labels
from eigenrhythm.model.perceiver import TasteEnsemble, TasteMember, n_params

log = logging.getLogger(__name__)


@dataclass
class Variant:
    name: str = "p2"
    hard_negatives: bool = False
    actr_weighting: bool = True
    actr_regression: bool = True
    infonce: bool = False
    grl: bool = False
    use_mulan: bool = True
    graded_intensity: bool = True
    residual_anchor: bool = True
    multi_aspect: bool = True
    use_skips: bool = True
    hn_fraction: float = 0.05
    infonce_weight: float = 0.05
    actr_weight: float = 0.1
    grl_weight: float = 0.02
    grl_lambda_max: float = 0.15
    residual_alpha: float = 0.35
    residual_l2: float = 0.08
    anchor_protos: int = 8
    anchor_proto_weight: float = 0.25
    anchor_proto_tau: float = 0.20
    dropout: float | None = None
    weight_decay: float | None = None
    noise_std: float = 0.07
    member_subsample: float = 1.0
    artist_balanced: bool = False
    cross_artist_unplayed: bool = False
    pair_weight_power: float = 1.05
    # Phase 3: 30s-preview domain-gap augmentation + uncertainty/familiarity-gated residual anchor
    preview_aug_prob: float = 0.0
    preview_aug_jitter: float = 0.08
    gated_anchor: bool = False
    train_with_anchor: bool = True
    gate_min: float = 0.30
    gate_max: float = 0.90
    gate_bias: float = 0.35
    gate_fam_w: float = 0.80
    gate_unc_w: float = 0.80
    # Phase 5: frontier brain extensions (per docs/FRONTIER_RESEARCH.md; Lorentz dropped)
    arch: str = "perceiver"           # "perceiver" | "signed_maxsim"
    pu_debias: bool = False           # Tier S #1: 3-tier PU-safe negatives + skip-contrastive repulsion
    pu_safe_neg_quantile: float = 0.35  # bottom quantile of frozen-sim unplayed tracks eligible as PU-safe negs
    pu_local_weight: float = 0.22     # downweight for PU-safe local unplayed negatives (0.0-0.25)
    skip_contrastive_weight: float = 0.18
    use_ple_heads: bool = False       # Tier S #2: REACTA + PLE-lite decoupled (h_surv, h_appeal, h_sticky)
    ple_surv_weight: float = 0.35
    ple_sticky_weight: float = 0.35
    use_cf_projector: bool = False    # Tier S #3: Global CF SigLIP+SVD projector (dual-space)
    use_acarec: bool = False          # Tier S #3: ACARec artist-catalog pooling (50% modality dropout)
    acarec_dropout: float = 0.50
    use_temporal: bool = False        # Tier S #4: K=6 temporal sub-tokens
    use_stems: bool = False           # Tier S #4: 4-stem HTDemucs + RMS energy gates
    use_veto: bool = False            # Tier S #4: Energy-gated explicit skip-trained negative prototypes
    veto_loss_weight: float = 0.25
    use_chamfer: bool = False


VARIANTS = {
    # Phase 1 baselines (exact reproduction for apples-to-apples ablation in EVAL.md)
    "mil": Variant("mil", hard_negatives=False, actr_weighting=False, actr_regression=False, infonce=False,
                   grl=False, graded_intensity=False, residual_anchor=False, multi_aspect=False, use_skips=False,
                   noise_std=0.05),
    "p1-full": Variant("p1-full", hard_negatives=True, actr_weighting=True, actr_regression=True, infonce=True,
                       grl=True, graded_intensity=False, residual_anchor=False, multi_aspect=False, use_skips=False,
                       noise_std=0.05),
    # Phase 2 progressive ablation steps
    "p2-clean": Variant("p2-clean", hard_negatives=False, infonce=False, grl=False,
                        graded_intensity=False, residual_anchor=False, multi_aspect=False, use_skips=False,
                        noise_std=0.05),
    "p2-graded": Variant("p2-graded", hard_negatives=False, infonce=False, grl=False,
                         graded_intensity=True, residual_anchor=False, multi_aspect=False, use_skips=True),
    "p2-residual": Variant("p2-residual", hard_negatives=False, infonce=False, grl=False,
                           graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                           residual_alpha=0.38, residual_l2=0.06, dropout=0.52, weight_decay=0.28,
                           member_subsample=0.80),
    "p2": Variant("p2", hard_negatives=False, infonce=False, grl=False,
                  graded_intensity=True, residual_anchor=True, multi_aspect=True, use_skips=True,
                  residual_alpha=0.38, residual_l2=0.06, dropout=0.52, weight_decay=0.28,
                  member_subsample=0.80),
    # Phase 3: 30s-preview domain-gap aug + uncertainty/familiarity-gated residual anchor
    "p3-preview-aug": Variant("p3-preview-aug", hard_negatives=False, infonce=False, grl=False,
                              graded_intensity=True, residual_anchor=False, multi_aspect=False, use_skips=True,
                              dropout=0.45, weight_decay=0.20, noise_std=0.07, member_subsample=1.0,
                              preview_aug_prob=0.25, preview_aug_jitter=0.05),
    "p3": Variant("p3", hard_negatives=False, infonce=False, grl=False,
                  graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                  gated_anchor=True, train_with_anchor=False,
                  gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                  dropout=0.45, weight_decay=0.20, noise_std=0.07, member_subsample=1.0,
                  preview_aug_prob=0.25, preview_aug_jitter=0.05),
    # Phase 5 frontier staged ablation ladder (docs/FRONTIER_RESEARCH.md)
    # Milestone 5.1: Tier S #1 (PU 3-tier negs w/ zero unplayed local poisoning + skip-contrastive) + Tier S #2 (PLE-lite)
    "p5-pu-ple": Variant("p5-pu-ple", hard_negatives=False, infonce=False, grl=False,
                         graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                         gated_anchor=True, train_with_anchor=False,
                         gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                         dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                         preview_aug_prob=0.25, preview_aug_jitter=0.05,
                         pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                         skip_contrastive_weight=0.18, use_ple_heads=True, use_veto=True),
    # Milestone 5.2: + Tier S #3 (Global CF SigLIP+SVD Projector + ACARec artist-catalog pooling w/ 50% dropout)
    "p5-cf-acarec": Variant("p5-cf-acarec", hard_negatives=False, infonce=False, grl=False,
                            graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                            gated_anchor=True, train_with_anchor=False,
                            gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                            dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                            preview_aug_prob=0.25, preview_aug_jitter=0.05,
                            pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                            skip_contrastive_weight=0.18, use_ple_heads=True, use_veto=True,
                            use_cf_projector=True, use_acarec=True, acarec_dropout=0.50),
    # Milestone 5.3a: + Tier S #4 Factorized 4-stem + K=6 temporal-arc Perceiver MIL + energy-gated veto
    "p5-perceiver-v2": Variant("p5-perceiver-v2", arch="perceiver", hard_negatives=False, infonce=False, grl=False,
                               graded_intensity=True, residual_anchor=True, multi_aspect=True, use_skips=True,
                               gated_anchor=True, train_with_anchor=False,
                               gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                               dropout=0.48, weight_decay=0.24, noise_std=0.07, member_subsample=1.0,
                               preview_aug_prob=0.25, preview_aug_jitter=0.05,
                               pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                               skip_contrastive_weight=0.18, use_ple_heads=True,
                               use_cf_projector=True, use_acarec=True, acarec_dropout=0.50,
                               use_temporal=True, use_stems=True, use_veto=True, use_chamfer=True),
    # Milestone 5.3b: + Tier S #4 Parameter-lean Energy-Gated Signed MaxSim (head-to-head duel vs Perceiver!)
    "p5-maxsim-v2": Variant("p5-maxsim-v2", arch="signed_maxsim", hard_negatives=False, infonce=False, grl=False,
                            graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                            gated_anchor=True, train_with_anchor=False,
                            gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                            dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                            preview_aug_prob=0.25, preview_aug_jitter=0.05,
                            pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                            skip_contrastive_weight=0.18, use_ple_heads=True,
                            use_cf_projector=True, use_acarec=True, acarec_dropout=0.50,
                            use_temporal=True, use_stems=True, use_veto=True),
    # Clean stem+temporal + pure audio-only Global CF projector (NO ACARec -> zero seen/unseen train-test shift!)
    "p5-maxsim-cf": Variant("p5-maxsim-cf", arch="signed_maxsim", hard_negatives=False, infonce=False, grl=False,
                            graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                            gated_anchor=True, train_with_anchor=False,
                            gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                            dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                            preview_aug_prob=0.25, preview_aug_jitter=0.05,
                            pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                            skip_contrastive_weight=0.18, use_ple_heads=True,
                            use_cf_projector=True, use_acarec=False,
                            use_temporal=True, use_stems=True, use_veto=True),
    # Clean stem+temporal without CF/ACARec for exact component ablation
    "p5-stem-temporal": Variant("p5-stem-temporal", arch="signed_maxsim", hard_negatives=False, infonce=False, grl=False,
                                graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                                gated_anchor=True, train_with_anchor=False,
                                gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                                dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                                preview_aug_prob=0.25, preview_aug_jitter=0.05,
                                pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                                skip_contrastive_weight=0.18, use_ple_heads=True,
                                use_temporal=True, use_stems=True, use_veto=True),
    # alias `full` -> verified Phase 5 winning production default (Energy-Gated Signed MaxSim + 4-stems + K=6 temporal)
    "full": Variant("full", arch="signed_maxsim", hard_negatives=False, infonce=False, grl=False,
                    graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                    gated_anchor=True, train_with_anchor=False,
                    gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                    dropout=0.45, weight_decay=0.22, noise_std=0.07, member_subsample=1.0,
                    preview_aug_prob=0.25, preview_aug_jitter=0.05,
                    pu_debias=True, pu_safe_neg_quantile=0.30, pu_local_weight=0.22,
                    skip_contrastive_weight=0.18, use_ple_heads=True,
                    use_temporal=True, use_stems=True, use_veto=True),
}


def apply_preview_domain_aug(
    omar: torch.Tensor,
    mulan: torch.Tensor,
    prob: float = 0.30,
    jitter_std: float = 0.08,
    generator: torch.Generator | None = None,
    *,
    omar_stems: torch.Tensor | None = None,
    stem_active: torch.Tensor | None = None,
    dynamics: torch.Tensor | None = None,
    raw_dynamics: torch.Tensor | None = None,
):
    """30s-preview domain-gap augmentation: with probability `prob` per item, replace all S sections
    with jittered copies of one randomly chosen section so full-song multi-section training transfers
    cleanly to 30s preview clips whose 3 windows are near-identical.

    Jitter is scaled relative to each tensor's per-coordinate signal std so low-variance embeddings
    (e.g. unit-norm MuQ-MuLan) are never overwhelmed by noise.
    """
    has_extra = (omar_stems is not None) or (stem_active is not None) or (dynamics is not None)
    has_raw_dyn = raw_dynamics is not None
    if prob <= 0.0 or omar.shape[0] == 0 or omar.shape[1] <= 1:
        if has_raw_dyn:
            return omar, mulan, omar_stems, stem_active, dynamics, raw_dynamics
        if has_extra:
            return omar, mulan, omar_stems, stem_active, dynamics
        return omar, mulan
    B, S = omar.shape[0], omar.shape[1]
    dev = omar.device
    mask = torch.rand(B, device=dev, generator=generator) < prob
    if not mask.any():
        if has_raw_dyn:
            return omar, mulan, omar_stems, stem_active, dynamics, raw_dynamics
        if has_extra:
            return omar, mulan, omar_stems, stem_active, dynamics
        return omar, mulan
    o_out = omar.clone()
    m_out = mulan.clone()
    sel = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    sec_idx = torch.randint(0, S, (sel.shape[0],), device=dev, generator=generator)
    if omar.ndim == 5:
        o_rep = omar[sel, sec_idx].unsqueeze(1).expand(-1, S, -1, -1, -1).clone()
    else:
        o_rep = omar[sel, sec_idx].unsqueeze(1).expand(-1, S, -1, -1).clone()
    m_rep = mulan[sel, sec_idx].unsqueeze(1).expand(-1, S, -1).clone()
    if jitter_std > 0.0:
        o_sd = float(omar.detach().std().clamp(min=1e-4).item())
        m_sd = float(mulan.detach().std().clamp(min=1e-4).item())
        o_rep = o_rep + torch.empty_like(o_rep).normal_(0.0, jitter_std * o_sd, generator=generator)
        m_rep = m_rep + torch.empty_like(m_rep).normal_(0.0, jitter_std * m_sd, generator=generator)
    o_out[sel] = o_rep
    m_out[sel] = m_rep
    if not has_extra and not has_raw_dyn:
        return o_out, m_out
    st_out = omar_stems.clone() if omar_stems is not None else None
    act_out = stem_active.clone() if stem_active is not None else None
    dyn_out = dynamics.clone() if dynamics is not None else None
    raw_dyn_out = raw_dynamics.clone() if raw_dynamics is not None else None
    if st_out is not None:
        st_rep = omar_stems[sel, sec_idx].unsqueeze(1).expand(-1, S, -1, -1, -1).clone()
        if jitter_std > 0.0:
            st_sd = float(omar_stems.detach().std().clamp(min=1e-4).item())
            st_rep = st_rep + torch.empty_like(st_rep).normal_(0.0, jitter_std * st_sd, generator=generator)
        st_out[sel] = st_rep
    if act_out is not None:
        act_out[sel] = stem_active[sel, sec_idx].unsqueeze(1).expand(-1, S, -1)
    if dyn_out is not None:
        dyn_rep = dynamics[sel, sec_idx].unsqueeze(1).expand(-1, S, -1).clone()
        if jitter_std > 0.0:
            dn_sd = float(dynamics.detach().std().clamp(min=1e-4).item())
            dyn_rep = dyn_rep + torch.empty_like(dyn_rep).normal_(0.0, jitter_std * 0.5 * dn_sd, generator=generator)
        dyn_out[sel] = dyn_rep
    if raw_dyn_out is not None:
        raw_dyn_out[sel] = raw_dynamics[sel, sec_idx].unsqueeze(1).expand(-1, S, -1)
        return o_out, m_out, st_out, act_out, dyn_out, raw_dyn_out
    return o_out, m_out, st_out, act_out, dyn_out


class Feats:
    """dense tensors for a subset of store rows (supports both legacy 4D and frontier v2 5D+stems+CF+ACARec)."""

    def __init__(
        self,
        store: EmbeddingStore,
        keys: list[str],
        *,
        use_temporal: bool = False,
        use_stems: bool = False,
        cf_emb: torch.Tensor | None = None,
        artist_cf_emb: torch.Tensor | None = None,
        artist_cf_mask: torch.Tensor | None = None,
    ):
        rows = store.rows(keys)
        self.mulan = torch.from_numpy(store.mulan[rows].astype(np.float32))
        self.omar_stems: torch.Tensor | None = None
        self.stem_active: torch.Tensor | None = None
        self.dynamics: torch.Tensor | None = None
        self.cf_emb: torch.Tensor | None = cf_emb.float() if cf_emb is not None else None
        self.artist_cf_emb: torch.Tensor | None = artist_cf_emb.float() if artist_cf_emb is not None else None
        self.artist_cf_mask: torch.Tensor | None = artist_cf_mask.bool() if artist_cf_mask is not None else None
        if (use_temporal or use_stems) and store.has_v2:
            want = []
            if use_temporal:
                want.append("omar_temporal")
            if use_stems:
                want.extend(["omar_stems", "stem_active", "dynamics"])
            v2 = store.get_v2_arrays(keys, fields=tuple(want))
            if use_temporal:
                self.omar = torch.from_numpy(v2["omar_temporal"].astype(np.float16))
            else:
                self.omar = torch.from_numpy(store.omar[rows].astype(np.float32))
            if use_stems:
                self.omar_stems = torch.from_numpy(v2["omar_stems"].astype(np.float16))
                self.stem_active = torch.from_numpy(v2["stem_active"].astype(bool))
                self.dynamics = torch.from_numpy(v2["dynamics"].astype(np.float32))
        else:
            self.omar = torch.from_numpy(store.omar[rows].astype(np.float32))

    def __len__(self):
        return self.omar.shape[0]


def _device(cfg: Config) -> str:
    return resolve_device(cfg.get("model.device", "auto"))


def fit_frozen_anchor(feats: Feats, lab: SplitLabels, use_mulan: bool = True,
                      k_protos: int = 8, proto_weight: float = 0.25,
                      proto_tau: float = 0.20, pure_actr: bool = False) -> dict[str, torch.Tensor]:
    """fit calibrated frozen multi-prototype cosine anchor strictly on training items.

    Adaptively corrects raw representation pathologies when detected strictly on training items:
      - If MuQ-MuLan exhibits cone anisotropy (`||mean(unit_mulan)||^2 > 0.15`), centers `mulan`
        by its training mean before L2-normalization.
      - If OMAR-RQ exhibits a dominant PC1 (explained variance > 0.30, e.g. 84.5% loudness PC1),
        shrinks PC1 by 85% before L2-normalization.
      - Down-weights OMAR (`0.25`) relative to MuQ-MuLan (`1.0`) when both are active.
    """
    om_raw = feats.omar.float().mean(dim=2) if feats.omar.ndim == 5 else feats.omar.float()
    om_sec = om_raw.mean(dim=2)                                    # (N,S,od)
    anc_om_mu = om_sec.mean(dim=(0, 1), keepdim=True)
    anc_om_sd = om_sec.std(dim=(0, 1), keepdim=True) + 1e-6
    om_z = (om_sec - anc_om_mu) / anc_om_sd
    od = om_z.shape[-1]
    anc_om_pc1 = torch.zeros(od, dtype=torch.float32)
    om_pc1_shrink = 0.85
    pc1_ratio = 0.0
    if om_z.shape[0] >= 16:
        om_flat = om_z.reshape(-1, od)
        try:
            _u, s_vals, v = torch.svd_lowrank(om_flat, q=1, niter=4)
            total_energy = float(om_flat.pow(2).sum().item())
            pc1_ratio = float((s_vals[0].item() ** 2) / max(total_energy, 1e-8))
            if pc1_ratio > 0.30:
                anc_om_pc1 = F.normalize(v[:, 0], dim=0)
                proj1 = torch.einsum("bsd,d->bs", om_z, anc_om_pc1).unsqueeze(-1) * anc_om_pc1.view(1, 1, -1)
                om_z = om_z - om_pc1_shrink * proj1
        except Exception:  # noqa: BLE001
            pass
    om_n = F.normalize(om_z, dim=-1)
    mu_raw = feats.mulan.float()
    mu_unit_mean = F.normalize(mu_raw, dim=-1).mean(dim=(0, 1))
    cone_anisotropy = float(mu_unit_mean.pow(2).sum().item())
    if mu_raw.shape[0] >= 16 and cone_anisotropy > 0.15:
        anc_mu_mu = mu_raw.mean(dim=(0, 1), keepdim=True)
    else:
        anc_mu_mu = torch.zeros((1, 1, mu_raw.shape[-1]), dtype=torch.float32)
    downweight_om = use_mulan and (pc1_ratio > 0.30 or cone_anisotropy > 0.15 or mu_raw.shape[-1] >= 128)
    om_w = 0.25 if downweight_om else 1.0
    parts = [om_w * om_n]
    if use_mulan:
        parts.append(F.normalize(mu_raw - anc_mu_mu, dim=-1))
    if feats.cf_emb is not None:
        cf_s = F.normalize(feats.cf_emb.float(), dim=-1).unsqueeze(1).expand(-1, om_n.shape[1], -1)
        parts.append(cf_s)
    v_sec = F.normalize(torch.cat(parts, dim=-1), dim=-1) if len(parts) > 1 else parts[0]
    v_trk = F.normalize(v_sec.mean(dim=1), dim=-1).numpy()         # (N,D)

    # positive anchor weights: ACT-R recency (pure exp(actr) avoids double-counting play volume)
    fin = np.isfinite(lab.actr)
    if fin.any():
        if pure_actr:
            w_all = np.where(fin, np.exp(np.clip(lab.actr, -20.0, 20.0)), 0.0)
        else:
            w_all = np.where(fin, np.exp(np.clip(lab.actr, -20.0, 20.0)) * np.log1p(np.maximum(lab.n_plays, 1)), 0.0)
        # gently include QL-only positive plays with modest weight
        if len(lab.intensity) == len(lab.actr):
            ql_only = (~fin) & (lab.intensity > 0)
            if ql_only.any():
                med_w = float(np.median(w_all[fin])) * 0.25
                w_all[ql_only] = med_w * lab.intensity[ql_only]
    elif len(lab.intensity) == len(lab.actr) and (lab.intensity > 0).any():
        w_all = np.maximum(lab.intensity, 0.0)
    else:
        w_all = np.ones(len(lab.actr), dtype=np.float64)

    pos = w_all > 0
    X = v_trk[pos]
    w = w_all[pos]
    w = w / (w.sum() + 1e-12)
    centroid = (X * w[:, None]).sum(0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

    # deterministic weighted spherical k-means++ for multi-taste prototypes
    K = max(1, min(k_protos, len(X)))
    centers = [X[int(np.argmax(w))]]
    for _ in range(1, K):
        sims = np.max(X @ np.stack(centers).T, axis=1)
        dist = np.maximum(1.0 - sims, 1e-6) * w
        centers.append(X[int(np.argmax(dist))])
    C = np.stack(centers)
    for _ in range(12):
        assign = np.argmax(X @ C.T, axis=1)
        new_c = []
        for k in range(K):
            m = assign == k
            if m.any():
                ck = (X[m] * w[m, None]).sum(0)
                new_c.append(ck / (np.linalg.norm(ck) + 1e-8))
            else:
                new_c.append(C[k])
        C = np.stack(new_c)
    if K < k_protos:
        pad = np.repeat(centroid[None, :], k_protos - K, axis=0)
        C = np.concatenate([C, pad], axis=0)

    # compute raw anchor scores on training set to calibrate mean=0, std=1
    cent_t = torch.from_numpy(centroid.astype(np.float32))
    prot_t = torch.from_numpy(C.astype(np.float32))
    v_trk_t = torch.from_numpy(v_trk.astype(np.float32))
    sg_trk = v_trk_t @ cent_t
    sg_sec = v_sec @ cent_t
    if proto_weight > 0:
        sp_all = torch.einsum("bsd,kd->bsk", v_sec, prot_t)
        sp_sec = proto_tau * (torch.logsumexp(sp_all / proto_tau, dim=-1) - math.log(prot_t.shape[0]))
        s_sec = (1.0 - proto_weight) * sg_sec + proto_weight * sp_sec
    else:
        s_sec = sg_sec
    if s_sec.shape[1] > 1:
        raw = 0.50 * sg_trk + 0.25 * s_sec.mean(dim=1) + 0.10 * s_sec.max(dim=1).values + 0.15 * s_sec.min(dim=1).values
    else:
        raw = sg_trk
    anc_mu = raw.mean()
    anc_sd = raw.std() + 1e-6
    z_train = (raw - anc_mu) / anc_sd
    fam_train = (v_trk_t @ prot_t.T).max(dim=-1).values
    fam_mu = fam_train.mean()
    fam_sd = fam_train.std() + 1e-6
    return {
        "anc_om_mu": anc_om_mu,
        "anc_om_sd": anc_om_sd,
        "anc_om_pc1": anc_om_pc1,
        "anc_om_weight": torch.tensor(float(om_w)),
        "anc_mu_mu": anc_mu_mu,
        "anc_centroid": cent_t,
        "anc_protos": prot_t,
        "anc_mu": anc_mu,
        "anc_sd": anc_sd,
        "anc_proto_weight": torch.tensor(float(proto_weight)),
        "anc_proto_tau": torch.tensor(float(proto_tau)),
        "fam_mu": fam_mu,
        "fam_sd": fam_sd,
        "z_train": z_train,
    }


def make_pu_labels(
    cfg: Config,
    store: EmbeddingStore,
    lab: SplitLabels,
    *,
    exclude_artists: set[str] | None = None,
    max_bg_per_source: int = 1200,
    seed: int = 7,
) -> SplitLabels:
    """Tier S #1: Construct 3-tier PU-safe training labels (ZERO unplayed local-library poisoning!).

    1. Drops unplayed local library tracks (`source == 0` and `intensity == 0`) from negative pools
       so hidden future positives in `chrono/new` are NEVER suppressed as false negatives.
    2. Injects domain-matched global out-of-library background negatives (`candidates.bucket = 'outside'`):
       - For local full tracks (`source == 0`): uses `audio_kind = 'full_3x15s'` outside tracks when
         available (exact same 3x15s structural audio domain as local FLACs!).
       - For 30s history previews (`source == 1`): uses `preview_30s` outside tracks.
       - Strictly excludes any artist in `exclude_artists` (zero unseen-artist leakage!).
    """
    from eigenrhythm.db import connect
    from eigenrhythm.textnorm import norm_artist

    excl = {norm_artist(a) for a in (exclude_artists or set()) if a}
    rng = np.random.default_rng(seed)

    # Keep all played tracks, all explicit skips (intensity < 0), and all non-local items
    keep = [j for j in range(len(lab.train_keys)) if (lab.source[j] != 0) or (lab.intensity[j] != 0.0)]
    if len(keep) < 5:
        return lab
    k_arr = np.array(keep, dtype=np.int64)
    kept_keys = [lab.train_keys[j] for j in keep]
    kept_set = set(kept_keys)

    # Query out-of-library `outside` candidates present in `store`, separated by audio domain
    bg_full: list[tuple[str, str]] = []
    bg_prev: list[tuple[str, str]] = []
    try:
        con = connect(cfg.path("paths.db"))
        for r in con.execute(
            "SELECT id, artist, COALESCE(audio_kind, 'preview_30s') AS ak "
            "FROM candidates WHERE bucket='outside'"
        ):
            k = f"candidate:{r['id']}"
            if k in kept_set or not store.has(k):
                continue
            na = norm_artist(r["artist"])
            if excl and na in excl:
                continue
            if r["ak"] == "full_3x15s":
                bg_full.append((k, na))
            else:
                bg_prev.append((k, na))
        con.close()
    except Exception:  # noqa: BLE001
        pass

    # For source=0 (local tracks), ONLY use domain-matched full_3x15s outside tracks (if >=64 exist);
    # otherwise rely strictly on within-played + real skips (zero preview-vs-FLAC domain leakage!)
    bg_s0 = bg_full if len(bg_full) >= 64 else []
    bg_s1 = bg_prev if (np.any(lab.source[k_arr] == 1) and len(bg_prev) >= 32) else []
    if len(bg_s0) > max_bg_per_source:
        idx0 = rng.choice(len(bg_s0), size=max_bg_per_source, replace=False)
        bg_s0 = [bg_s0[int(i)] for i in idx0]
    if len(bg_s1) > max_bg_per_source:
        idx1 = rng.choice(len(bg_s1), size=max_bg_per_source, replace=False)
        bg_s1 = [bg_s1[int(i)] for i in idx1]

    bg_keys = [k for k, _ in bg_s0] + [k for k, _ in bg_s1]
    bg_arts = [a for _, a in bg_s0] + [a for _, a in bg_s1]
    bg_srcs = np.array([0] * len(bg_s0) + [1] * len(bg_s1), dtype=np.int64)
    nb = len(bg_keys)

    return SplitLabels(
        train_keys=kept_keys + bg_keys,
        actr=np.concatenate([lab.actr[k_arr], np.full(nb, -np.inf)]),
        n_plays=np.concatenate([lab.n_plays[k_arr], np.zeros(nb, dtype=np.int64)]),
        hard_neg=np.concatenate([lab.hard_neg[k_arr], np.zeros(nb, dtype=bool)]),
        source=np.concatenate([lab.source[k_arr], bg_srcs]),
        artist_ids=np.concatenate([lab.artist_ids[k_arr], np.zeros(nb, dtype=np.int64)]),
        n_artists=lab.n_artists,
        session_pairs=[],
        hn_pairs=[],
        intensity=np.concatenate([lab.intensity[k_arr], np.zeros(nb, dtype=np.float64)]),
        skip_penalty=np.concatenate([lab.skip_penalty[k_arr], np.zeros(nb, dtype=np.float64)]),
        n_days=np.concatenate([lab.n_days[k_arr], np.zeros(nb, dtype=np.int64)]),
        ql_plays=np.concatenate([lab.ql_plays[k_arr], np.zeros(nb, dtype=np.int64)]),
        ql_skips=np.concatenate([lab.ql_skips[k_arr], np.zeros(nb, dtype=np.int64)]),
        artist_names=[lab.artist_names[j] for j in keep] + bg_arts,
        durations=np.concatenate([lab.durations[k_arr], np.full(nb, 210.0)]),
    )


def _target_signal(lab: SplitLabels, variant: Variant) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """return (target_y, pos_indices, skip_neg_indices)."""
    if variant.graded_intensity and len(lab.intensity) == len(lab.actr):
        y = lab.intensity.copy()
        if not variant.use_skips:
            y = np.maximum(y, 0.0)
        pos = np.where(y > 0)[0]
        neg = np.where(y < 0)[0] if variant.use_skips else np.zeros(0, dtype=np.int64)
        return y, pos, neg
    # Phase 1 ACT-R target
    A = lab.actr.copy()
    played = np.where(np.isfinite(A))[0]
    a_min = A[played].min() if len(played) else 0.0
    A_f = np.where(np.isfinite(A), A, a_min - 1.0)
    return A_f, played, np.zeros(0, dtype=np.int64)


def _member_kw(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant) -> dict:
    dropout = variant.dropout if variant.dropout is not None else float(cfg.get("model.dropout", 0.45))
    is_5d = feats.omar.ndim == 5
    temporal_k = int(feats.omar.shape[2]) if is_5d else 1
    n_groups = int(feats.omar.shape[3]) if is_5d else int(feats.omar.shape[2])
    omar_dim = int(feats.omar.shape[4]) if is_5d else int(feats.omar.shape[3])
    use_stems = bool(variant.use_stems and feats.omar_stems is not None and feats.stem_active is not None)
    dyn_dim = int(feats.dynamics.shape[2]) if (use_stems and feats.dynamics is not None) else 16
    cf_dim = int(feats.cf_emb.shape[1]) if (variant.use_cf_projector and feats.cf_emb is not None) else 0
    acarec_dim = int(feats.artist_cf_emb.shape[1]) if (variant.use_acarec and feats.artist_cf_emb is not None) else 0
    dim = 192 if variant.arch == "signed_maxsim" else int(cfg.get("model.dim", 256))
    protos = 14 if variant.arch == "signed_maxsim" else int(cfg.get("model.prototypes", 12))
    return {
        "dim": dim,
        "prototypes": protos,
        "n_artists": lab.n_artists,
        "dropout": dropout,
        "use_mulan": variant.use_mulan,
        "n_groups": n_groups,
        "omar_dim": omar_dim,
        "mulan_dim": int(feats.mulan.shape[2]),
        "multi_aspect": variant.multi_aspect,
        "temporal_k": temporal_k,
        "use_stems": use_stems,
        "n_stems": int(feats.omar_stems.shape[2]) if use_stems else 4,
        "dynamics_dim": dyn_dim,
        "use_veto": variant.use_veto,
        "use_chamfer": variant.use_chamfer,
        "cf_dim": cf_dim,
        "acarec_dim": acarec_dim,
        "use_ple_heads": variant.use_ple_heads,
    }


def _d2q_sticky_targets(lab: SplitLabels) -> tuple[np.ndarray, np.ndarray]:
    """D2Q duration-deconfounded conditional repeat stickiness target on PLAYED items only.

    Within 4 track-duration quartiles, normalizes log1p(total_plays) into [0, 1] and computes
    whether a played track became a repeat (>= 2 plays) so long tracks are never penalized against
    short tracks. Returns (played_mask, sticky_target in [0, 1]).
    """
    tot_p = lab.n_plays + (lab.ql_plays if len(lab.ql_plays) == len(lab.n_plays) else 0)
    played = tot_p >= 1
    y_st = np.zeros(len(tot_p), dtype=np.float32)
    if played.sum() < 4:
        return played, y_st
    durs = lab.durations if len(lab.durations) == len(tot_p) else np.full(len(tot_p), 210.0)
    p_durs = durs[played]
    q_edges = np.quantile(p_durs, [0.25, 0.50, 0.75])
    strata = np.digitize(durs, q_edges)  # 0..3
    log_p = np.log1p(tot_p.astype(np.float64))
    is_rep = (tot_p >= 2).astype(np.float64)
    for st_id in range(4):
        m = played & (strata == st_id)
        if m.sum() >= 2:
            vals = log_p[m]
            rk = (vals - vals.min()) / (vals.max() - vals.min() + 1e-6)
            # Blend binary repeat indicator (0.65) + duration-deconfounded quantile intensity (0.35)
            y_st[m] = (0.65 * is_rep[m] + 0.35 * rk).astype(np.float32)
        elif m.any():
            y_st[m] = is_rep[m].astype(np.float32)
    return played, y_st


def _build_member(arch: str, kw: dict):
    if arch == "signed_maxsim":
        from eigenrhythm.model.signed_maxsim import SignedMaxSimMember
        return SignedMaxSimMember(**kw)
    return TasteMember(**kw)


def train_member(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant, seed: int,
                 epochs: int | None = None, verbose: bool = False,
                 z_anchor: torch.Tensor | None = None,
                 norm_stats: dict[str, torch.Tensor] | None = None,
                 pu_sim_scores: np.ndarray | None = None) -> TasteMember:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _device(cfg)
    wd = variant.weight_decay if variant.weight_decay is not None else float(cfg.get("model.weight_decay", 0.2))
    kw = _member_kw(cfg, feats, lab, variant)
    model = _build_member(variant.arch, kw).to(dev)
    use_stems = kw["use_stems"]
    use_cf = kw["cf_dim"] > 0
    use_ac = kw["acarec_dim"] > 0

    lazy_norm = norm_stats is not None
    if lazy_norm:
        om_src, mu_src = feats.omar, feats.mulan
        st_src = feats.omar_stems if use_stems else None
        act_src = feats.stem_active if use_stems else None
        dyn_src = feats.dynamics if use_stems else None
        cf_src = feats.cf_emb if use_cf else None
        ac_src = feats.artist_cf_emb if use_ac else None
        acm_src = feats.artist_cf_mask if use_ac else None
        om_mu_d = norm_stats["om_mu"].to(dev)
        om_sd_d = norm_stats["om_sd"].to(dev)
        mu_mu_d = norm_stats["mu_mu"].to(dev)
        mu_sd_d = norm_stats["mu_sd"].to(dev)
        st_mu_d = norm_stats["st_mu"].to(dev) if "st_mu" in norm_stats else None
        st_sd_d = norm_stats["st_sd"].to(dev) if "st_sd" in norm_stats else None
        dyn_mu_d = norm_stats["dyn_mu"].to(dev) if "dyn_mu" in norm_stats else None
        dyn_sd_d = norm_stats["dyn_sd"].to(dev) if "dyn_sd" in norm_stats else None
    else:
        om_src, mu_src = feats.omar.to(dev), feats.mulan.to(dev)
        st_src = feats.omar_stems.to(dev) if (use_stems and feats.omar_stems is not None) else None
        act_src = feats.stem_active.to(dev) if (use_stems and feats.stem_active is not None) else None
        dyn_src = feats.dynamics.to(dev) if (use_stems and feats.dynamics is not None) else None
        cf_src = feats.cf_emb.to(dev) if (use_cf and feats.cf_emb is not None) else None
        ac_src = feats.artist_cf_emb.to(dev) if (use_ac and feats.artist_cf_emb is not None) else None
        acm_src = feats.artist_cf_mask.to(dev) if (use_ac and feats.artist_cf_mask is not None) else None

    def _fetch(idx_np: np.ndarray, apply_ac_drop: bool = True):
        o = om_src[idx_np].to(dev, dtype=torch.float32)
        m = mu_src[idx_np].to(dev, dtype=torch.float32)
        st = st_src[idx_np].to(dev, dtype=torch.float32) if st_src is not None else None
        act = act_src[idx_np].to(dev, dtype=torch.bool) if act_src is not None else None
        dn = dyn_src[idx_np].to(dev, dtype=torch.float32) if dyn_src is not None else None
        raw_dn = dn
        cf = cf_src[idx_np].to(dev, dtype=torch.float32) if cf_src is not None else None
        ac = ac_src[idx_np].to(dev, dtype=torch.float32) if ac_src is not None else None
        acm = acm_src[idx_np].to(dev, dtype=torch.bool) if acm_src is not None else None
        if ac is not None and apply_ac_drop and variant.acarec_dropout > 0.0:
            # ACARec 50% artist-modality dropout so head stays calibrated for unseen artists!
            keep_m = (torch.rand(ac.shape[0], device=dev) >= variant.acarec_dropout)
            acm = (acm & keep_m) if acm is not None else keep_m
            ac = ac * acm.unsqueeze(-1).float()
        if lazy_norm:
            if o.ndim == 5:
                o = (o - om_mu_d.unsqueeze(2)) / om_sd_d.unsqueeze(2)
            else:
                o = (o - om_mu_d) / om_sd_d
            m = (m - mu_mu_d) / mu_sd_d
            if st is not None and st_mu_d is not None:
                st = (st - st_mu_d) / st_sd_d
            if dn is not None and dyn_mu_d is not None:
                dn = (dn - dyn_mu_d) / dyn_sd_d
        return o, m, st, act, dn, raw_dn, cf, ac, acm

    use_train_anc = variant.residual_anchor and variant.train_with_anchor and z_anchor is not None
    anc_t = z_anchor.to(dev) if use_train_anc else None

    Y, pos_all, neg_all = _target_signal(lab, variant)
    if len(pos_all) < 5:
        raise ValueError("not enough played items to train")

    if variant.member_subsample < 0.999 and len(pos_all) > 20:
        n_sub = max(10, int(len(pos_all) * variant.member_subsample))
        pos_idx = np.sort(rng.choice(pos_all, size=n_sub, replace=False))
    else:
        pos_idx = pos_all

    art_codes = np.arange(len(Y), dtype=np.int64)
    if lab.artist_names and len(lab.artist_names) == len(Y):
        umap = {a: n for n, a in enumerate(sorted(set(lab.artist_names)))}
        art_codes = np.array([umap[a] for a in lab.artist_names], dtype=np.int64)

    if variant.graded_intensity:
        pos_w = 0.25 + np.maximum(Y[pos_idx], 0.0)
        if variant.artist_balanced:
            _, inv, counts = np.unique(art_codes[pos_idx], return_inverse=True, return_counts=True)
            pos_w = pos_w / np.sqrt(counts[inv].astype(np.float64))
        pos_p = pos_w / pos_w.sum()
    else:
        pos_p = None

    nonzero = (Y != 0) if variant.graded_intensity else np.isfinite(lab.actr)
    z_mu = float(Y[nonzero].mean()) if nonzero.any() else 0.0
    z_sd = float(Y[nonzero].std() + 1e-6) if nonzero.any() else 1.0

    # Tier S #1: PU-safe 3-tier negative pools (used with make_pu_labels: zero unplayed local tracks!)
    #   - Tier 1: explicit real skips (Y < 0, weight 1.0)
    #   - Tier 2a: within-played lower-intensity items (Y > 0, weight 1.0)
    #   - Tier 2b: domain-matched global out-of-library background negatives (Y == 0 in PU labels, weight pu_local_weight)
    by_source = {s: np.where(lab.source == s)[0] for s in np.unique(lab.source)}
    pos_by_source = {s: pos_idx[lab.source[pos_idx] == s] for s in np.unique(lab.source)}
    neg_by_source = {s: neg_all[lab.source[neg_all] == s] for s in np.unique(lab.source)}
    pu_safe_unplayed_by_source: dict[int, np.ndarray] = {}
    pu_item_neg_weight = np.ones(len(Y), dtype=np.float32)
    if variant.pu_debias:
        for s_val, pool in by_source.items():
            unp = pool[Y[pool] == 0.0]
            if len(unp) > 0:
                # Homogeneous PU-safe negative filtering: strictly select the acoustically distant
                # bottom quantile (same audio codec, zero YouTube-vs-FLAC shortcut, never penalizes
                # close unplayed future positives!) and apply PU discount weight.
                if (
                    pu_sim_scores is not None
                    and len(unp) >= 20
                    and 0.0 < variant.pu_safe_neg_quantile < 1.0
                ):
                    thr = float(np.quantile(pu_sim_scores[unp], variant.pu_safe_neg_quantile))
                    safe_unp = unp[pu_sim_scores[unp] <= thr]
                    if len(safe_unp) >= 8:
                        unp = safe_unp
                pu_safe_unplayed_by_source[s_val] = unp
                pu_item_neg_weight[unp] = float(variant.pu_local_weight)
            else:
                pu_safe_unplayed_by_source[s_val] = np.zeros(0, dtype=np.int64)

    # Tier S #2: D2Q duration-deconfounded stickiness targets (conditional on played items only!)
    played_st_mask, y_sticky_np = _d2q_sticky_targets(lab)
    played_st_t = torch.tensor(played_st_mask, dtype=torch.bool, device=dev)
    y_sticky_t = torch.tensor(y_sticky_np, dtype=torch.float32, device=dev)
    pu_neg_w_t = torch.tensor(pu_item_neg_weight, dtype=torch.float32, device=dev)

    src_vals = sorted(by_source)
    src_pool = [by_source[s] for s in src_vals]
    src_pos_pool = [pos_by_source[s] for s in src_vals]
    src_neg_pool = [neg_by_source[s] for s in src_vals]
    src_pu_pool = [pu_safe_unplayed_by_source.get(s, by_source[s]) for s in src_vals]
    src_rank = {s: n for n, s in enumerate(src_vals)}
    pos_src = np.array([src_rank[s] for s in lab.source[pos_idx]])

    hn_pairs = None
    if variant.hard_negatives and lab.hn_pairs:
        valid_hn = [(a, b) for a, b in lab.hn_pairs if Y[a] > Y[b] + 1e-6]
        if valid_hn:
            hn_pairs = np.array(valid_hn, dtype=np.int64)
    sp = lab.session_pairs if variant.infonce else []
    sp_idx = np.array([(a, b) for a, b, _ in sp]) if sp else None
    sp_w = np.array([w for _, _, w in sp]) if sp else None
    if sp_w is not None:
        sp_w = sp_w / sp_w.sum()

    B = int(cfg.get("model.batch_size", 256))
    E = epochs or int(cfg.get("model.epochs", 20))
    steps_per_epoch = max(4, len(pos_idx) // B)
    total = E * steps_per_epoch
    lr = float(cfg.get("model.lr", 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.15)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=dev)
    nz_t = torch.tensor(nonzero, dtype=torch.bool, device=dev)
    art = torch.tensor(lab.artist_ids, device=dev)
    alpha = float(variant.residual_alpha)

    model.train()
    for step in range(total):
        if pos_p is not None:
            ii = rng.choice(len(pos_idx), size=B, p=pos_p)
        else:
            ii = rng.integers(0, len(pos_idx), B)
        i = pos_idx[ii]
        j = np.empty(B, dtype=np.int64)
        for sr, pool in enumerate(src_pool):
            msk = pos_src[ii] == sr
            n_m = int(msk.sum())
            if n_m == 0:
                continue
            if variant.pu_debias:
                # 3-tier PU-safe sampling: 45% within-played comparisons, 25% real skips (when present),
                # remainder strictly from acoustically distant PU-safe unplayed tracks (never hidden positives!)
                pp = src_pos_pool[sr]
                np_pool = src_neg_pool[sr]
                pu_p = src_pu_pool[sr]
                base_pool = pu_p if len(pu_p) >= 2 else pool
                j_s = base_pool[rng.integers(0, len(base_pool), n_m)]
                cursor = 0
                if len(pp) >= 4:
                    n_wp = int(n_m * 0.45)
                    j_s[:n_wp] = pp[rng.integers(0, len(pp), n_wp)]
                    cursor = n_wp
                if len(np_pool) >= 2:
                    n_sk = min(int(n_m * 0.25), n_m - cursor)
                    if n_sk > 0:
                        j_s[cursor : cursor + n_sk] = np_pool[rng.integers(0, len(np_pool), n_sk)]
            else:
                j_s = pool[rng.integers(0, len(pool), n_m)]
                if variant.graded_intensity:
                    pp = src_pos_pool[sr]
                    if len(pp) >= 4:
                        n_wp = int(n_m * 0.30)
                        j_s[:n_wp] = pp[rng.integers(0, len(pp), n_wp)]
                    np_pool = src_neg_pool[sr]
                    if len(np_pool) >= 2:
                        n_sk = int(n_m * 0.15)
                        start = min(int(n_m * 0.30), n_m - n_sk)
                        j_s[start : start + n_sk] = np_pool[rng.integers(0, len(np_pool), n_sk)]
            j[msk] = j_s

        if hn_pairs is not None:
            n_hn = int(B * variant.hn_fraction)
            pick = hn_pairs[rng.integers(0, len(hn_pairs), n_hn)]
            i[:n_hn], j[:n_hn] = pick[:, 0], pick[:, 1]

        hi = np.where(Y[i] >= Y[j], i, j)
        lo = np.where(Y[i] >= Y[j], j, i)
        keep = Y[hi] > Y[lo] + 1e-6
        if variant.pu_debias or (variant.graded_intensity and variant.cross_artist_unplayed):
            # Never treat unplayed tracks by the SAME artist as negatives (classic semi-cold future positives!)
            same_art_unplayed = (Y[lo] == 0.0) & (art_codes[hi] == art_codes[lo])
            keep = keep & (~same_art_unplayed)
        if not keep.any():
            continue
        hi, lo = hi[keep], lo[keep]
        idx = np.concatenate([hi, lo])
        o, m, st, act, dn, raw_dn, cf, ac, acm = _fetch(idx, apply_ac_drop=True)
        if variant.preview_aug_prob > 0.0:
            if raw_dn is not None:
                o, m, st, act, dn, raw_dn = apply_preview_domain_aug(
                    o, m, prob=variant.preview_aug_prob, jitter_std=variant.preview_aug_jitter,
                    omar_stems=st, stem_active=act, dynamics=dn, raw_dynamics=raw_dn,
                )
            elif st is not None or act is not None or dn is not None:
                o, m, st, act, dn = apply_preview_domain_aug(
                    o, m, prob=variant.preview_aug_prob, jitter_std=variant.preview_aug_jitter,
                    omar_stems=st, stem_active=act, dynamics=dn,
                )
            else:
                o, m = apply_preview_domain_aug(
                    o, m, prob=variant.preview_aug_prob, jitter_std=variant.preview_aug_jitter
                )
        if variant.noise_std > 0:
            # Scale Gaussian jitter relative to per-tensor signal std so raw low-variance inputs
            # are never drowned out, and mask stem noise strictly to active stems!
            o_sd = o.detach().std().clamp(min=1e-4)
            m_sd = m.detach().std().clamp(min=1e-4)
            o = o + (variant.noise_std * o_sd) * torch.randn_like(o)
            m = m + (variant.noise_std * m_sd) * torch.randn_like(m)
            if st is not None:
                st_sd = st.detach().std().clamp(min=1e-4)
                st_noise = (variant.noise_std * st_sd) * torch.randn_like(st)
                if act is not None:
                    st_noise = st_noise * act.unsqueeze(-1).unsqueeze(-1).float()
                st = st + st_noise
        lam = variant.grl_lambda_max * (2 / (1 + math.exp(-10 * step / total)) - 1) if variant.grl else 0.0
        with autocast_ctx(dev, cfg.get("model.amp", "auto")):
            out = model(
                o, m, grl_lambda=lam, omar_stems=st, stem_active=act, dynamics=dn, raw_dynamics=raw_dn,
                cf_emb=cf, artist_cf_emb=ac, artist_cf_mask=acm,
            )
            raw_s = out["h_appeal"] if variant.use_ple_heads else out["score"]
            pred = (anc_t[idx] + alpha * raw_s) if anc_t is not None else raw_s
            s_hi, s_lo = pred[: len(hi)], pred[len(hi):]

            if variant.graded_intensity:
                diff = (Y_t[hi] - Y_t[lo]).clamp(0.1, 8.0)
                top_boost = 1.0 + 0.45 * (Y_t[hi] >= 2.5).float()
                w = (diff ** float(variant.pair_weight_power)) * top_boost
                if variant.pu_debias:
                    # Apply 3-tier PU negative discount on unplayed local items vs full weight on skips/played!
                    w = w * pu_neg_w_t[lo]
                w = w / (w.mean() + 1e-8)
            elif variant.actr_weighting:
                w = (Y_t[hi] - Y_t[lo]).clamp(0.05, 4.0)
                w = w / (w.mean() + 1e-8)
            else:
                w = torch.ones(len(hi), device=dev)

            loss = (w * F.softplus(-(s_hi - s_lo))).mean()
            if anc_t is not None and variant.residual_l2 > 0:
                loss = loss + variant.residual_l2 * (raw_s ** 2).mean()

            # Tier S #1: Seshadri et al. (arXiv:2409.07367) explicit skip-contrastive repulsion
            sk_mask = Y_t[idx] < -0.1
            fav_mask = Y_t[idx] >= 1.5
            if variant.pu_debias and variant.skip_contrastive_weight > 0 and sk_mask.any() and fav_mask.any():
                e_fav = out["emb"][fav_mask]
                e_sk = out["emb"][sk_mask]
                # Repel skipped tracks away from liked-track centroid while keeping liked tracks coherent
                fav_c = F.normalize(e_fav.mean(dim=0, keepdim=True), dim=-1)
                sim_sk = (e_sk @ fav_c.T).squeeze(-1)
                sim_pos = (e_fav @ fav_c.T).squeeze(-1)
                loss_sc = F.softplus(4.0 * (sim_sk - 0.10)).mean() + 0.35 * F.relu(0.35 - sim_pos).mean()
                loss = loss + variant.skip_contrastive_weight * loss_sc

            # Tier S #4: Energy-gated explicit negative-prototype veto supervision (STRICTLY on real skips!)
            if variant.use_veto and variant.veto_loss_weight > 0:
                mv = out["max_veto"]
                v_loss = torch.tensor(0.0, device=dev)
                if sk_mask.any():
                    v_loss = v_loss + F.relu(1.2 - mv[sk_mask]).mean()
                if fav_mask.any():
                    v_loss = v_loss + F.relu(mv[fav_mask] - 0.15).pow(2).mean()
                loss = loss + variant.veto_loss_weight * v_loss

            # Tier S #2: PLE-lite decoupled task heads (h_surv + D2Q-deconfounded conditional h_sticky)
            if variant.use_ple_heads:
                # 1. h_surv: real skip (0) vs completed/played (1)
                surv_pos = Y_t[idx] > 0.2
                surv_m = surv_pos | sk_mask
                if sk_mask.any() and surv_pos.any():
                    y_surv = surv_pos[surv_m].float()
                    loss = loss + variant.ple_surv_weight * F.binary_cross_entropy_with_logits(
                        out["h_surv"][surv_m], y_surv
                    )
                # 2. h_sticky: strictly conditional on PLAYED items (D2Q duration-deconfounded!)
                st_m = played_st_t[idx]
                if st_m.sum() >= 4:
                    hs = out["h_sticky"][st_m]
                    ys = y_sticky_t[idx[st_m.cpu().numpy()]]
                    loss = loss + variant.ple_sticky_weight * F.binary_cross_entropy_with_logits(hs, ys)

            if variant.actr_regression:
                pmask = nz_t[idx]
                if pmask.any():
                    target = (Y_t[idx] - z_mu) / z_sd
                    loss = loss + variant.actr_weight * F.mse_loss(out["actr"][pmask], target[pmask])
            if variant.grl and lab.n_artists > 1:
                art_b = art[idx]
                if (art_b > 0).any():
                    loss = loss + variant.grl_weight * F.cross_entropy(out["artist_logits"], art_b, ignore_index=0)
            if sp_idx is not None and len(sp_idx) > 8:
                nb = min(128, len(sp_idx))
                pr = sp_idx[rng.choice(len(sp_idx), nb, p=sp_w, replace=len(sp_idx) < nb)]
                oa, ma, sta, acta, dna, rdna, cfa, aca, acma = _fetch(pr[:, 0], apply_ac_drop=True)
                ob, mb, stb, actb, dnb, rdnb, cfb, acb, acmb = _fetch(pr[:, 1], apply_ac_drop=True)
                ea = model(oa, ma, omar_stems=sta, stem_active=acta, dynamics=dna, raw_dynamics=rdna, cf_emb=cfa, artist_cf_emb=aca, artist_cf_mask=acma)["emb"]
                eb = model(ob, mb, omar_stems=stb, stem_active=actb, dynamics=dnb, raw_dynamics=rdnb, cf_emb=cfb, artist_cf_emb=acb, artist_cf_mask=acmb)["emb"]
                logits = ea @ eb.T / 0.1
                a_ids = torch.tensor(pr[:, 0], device=dev)
                b_ids = torch.tensor(pr[:, 1], device=dev)
                collide = ((a_ids[:, None] == a_ids[None, :]) | (a_ids[:, None] == b_ids[None, :]) |
                           (b_ids[:, None] == a_ids[None, :]) | (b_ids[:, None] == b_ids[None, :]))
                collide.fill_diagonal_(False)
                logits = logits.masked_fill(collide, -1e9)
                tgt = torch.arange(nb, device=dev)
                loss = loss + variant.infonce_weight * 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if verbose and step % steps_per_epoch == 0:
            log.info("[%s seed %d] epoch %d/%d loss %.4f", variant.name, seed, step // steps_per_epoch, E, loss.item())
    model.eval()
    return model.cpu()


def _member_worker(args):
    cfg, feats, lab, variant, seed, epochs, z_anchor, norm_stats, pu_sim_scores, threads = args
    torch.set_num_threads(threads)
    return train_member(
        cfg, feats, lab, variant, seed, epochs,
        z_anchor=z_anchor, norm_stats=norm_stats, pu_sim_scores=pu_sim_scores,
    ).state_dict()


def train_ensemble(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant, n: int | None = None,
                   seed0: int | None = None, epochs: int | None = None, verbose: bool = False) -> TasteEnsemble:
    n = n or int(cfg.get("model.ensemble", 5))
    seed0 = int(cfg.get("model.seed", 7)) if seed0 is None else seed0
    t = time.time()
    om_base = feats.omar.float().mean(dim=2) if feats.omar.ndim == 5 else feats.omar.float()
    om_mu = om_base.mean(dim=(0, 1), keepdim=True)
    om_sd = om_base.std(dim=(0, 1), keepdim=True) + 1e-6
    mu_mu = feats.mulan.mean(dim=(0, 1), keepdim=True)
    mu_sd = feats.mulan.std(dim=(0, 1), keepdim=True) + 1e-6

    kw = _member_kw(cfg, feats, lab, variant)
    use_stems = kw["use_stems"]
    is_heavy = (feats.omar.ndim == 5) or use_stems
    norm_stats: dict[str, torch.Tensor] | None = None
    st_mu = st_sd = dyn_mu = dyn_sd = None
    if use_stems and feats.omar_stems is not None:
        rng_s = np.random.default_rng(seed0)
        n_sub = min(len(feats), 2048)
        sub_i = rng_s.choice(len(feats), size=n_sub, replace=False)
        st_sub = feats.omar_stems[sub_i].float()
        st_mu = st_sub.mean(dim=(0, 1), keepdim=True)
        st_sd = st_sub.std(dim=(0, 1), keepdim=True) + 1e-6
        dyn_mu = feats.dynamics.mean(dim=(0, 1), keepdim=True)
        dyn_sd = feats.dynamics.std(dim=(0, 1), keepdim=True) + 1e-6

    if is_heavy:
        train_feats = feats
        norm_stats = {"om_mu": om_mu, "om_sd": om_sd, "mu_mu": mu_mu, "mu_sd": mu_sd}
        if st_mu is not None:
            norm_stats.update({"st_mu": st_mu, "st_sd": st_sd, "dyn_mu": dyn_mu, "dyn_sd": dyn_sd})
    else:
        train_feats = Feats.__new__(Feats)
        train_feats.omar = (feats.omar - om_mu) / om_sd
        train_feats.mulan = (feats.mulan - mu_mu) / mu_sd
        train_feats.omar_stems = None
        train_feats.stem_active = None
        train_feats.dynamics = None
        train_feats.cf_emb = feats.cf_emb
        train_feats.artist_cf_emb = feats.artist_cf_emb
        train_feats.artist_cf_mask = feats.artist_cf_mask

    anchor = None
    z_anchor = None
    pu_sim_scores = None
    if variant.residual_anchor or variant.pu_debias:
        anchor = fit_frozen_anchor(feats, lab, use_mulan=variant.use_mulan,
                                   k_protos=variant.anchor_protos,
                                   proto_weight=variant.anchor_proto_weight,
                                   proto_tau=variant.anchor_proto_tau,
                                   pure_actr=bool(variant.pu_debias))
        z_anchor = anchor["z_train"]
        if variant.pu_debias:
            # Strictly leak-free frozen similarity on training split for PU-safe negative selection!
            pu_sim_scores = anchor["z_train"].numpy().astype(np.float32)
        if not variant.residual_anchor:
            anchor = None
            z_anchor = None

    dev = _device(cfg)
    max_w = 3 if is_heavy else int(cfg.get("model.parallel_members", 5))
    workers = 1 if dev != "cpu" else min(n, max_w)
    if workers > 1:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor
        threads = max(1, (os.cpu_count() or 8) // workers)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            states = list(ex.map(_member_worker, [(cfg, train_feats, lab, variant, seed0 + 101 * k, epochs,
                                                   z_anchor, norm_stats, pu_sim_scores, threads) for k in range(n)]))
        members = []
        for st in states:
            m = _build_member(variant.arch, kw)
            m.load_state_dict(st)
            m.eval()
            members.append(m)
    else:
        members = [train_member(cfg, train_feats, lab, variant, seed0 + 101 * k, epochs, verbose,
                                z_anchor=z_anchor, norm_stats=norm_stats, pu_sim_scores=pu_sim_scores) for k in range(n)]
    log.info("trained %s ensemble (%d members, arch=%s) in %.0fs", variant.name, n, variant.arch, time.time() - t)
    ens = TasteEnsemble(n_members=0, anchor_protos=variant.anchor_protos, arch=variant.arch, **kw)
    ens.members = torch.nn.ModuleList(members)
    ens.register_buffer("head_mu", torch.zeros(n))
    ens.register_buffer("head_sd", torch.ones(n))
    ens.om_mu.copy_(om_mu)
    ens.om_sd.copy_(om_sd)
    ens.mu_mu.copy_(mu_mu)
    ens.mu_sd.copy_(mu_sd)
    if use_stems and st_mu is not None:
        ens.st_mu.copy_(st_mu)
        ens.st_sd.copy_(st_sd)
        ens.dyn_mu.copy_(dyn_mu)
        ens.dyn_sd.copy_(dyn_sd)
    pred_kw = {
        "omar_stems": feats.omar_stems if use_stems else None,
        "stem_active": feats.stem_active if use_stems else None,
        "dynamics": feats.dynamics if use_stems else None,
        "cf_emb": feats.cf_emb if kw["cf_dim"] > 0 else None,
        "artist_cf_emb": feats.artist_cf_emb if kw["acarec_dim"] > 0 else None,
        "artist_cf_mask": feats.artist_cf_mask if kw["acarec_dim"] > 0 else None,
    }
    if anchor is not None:
        ens.use_anchor.fill_(1.0)
        ens.residual_alpha.fill_(float(variant.residual_alpha))
        ens.anc_om_mu.copy_(anchor["anc_om_mu"])
        ens.anc_om_sd.copy_(anchor["anc_om_sd"])
        ens.anc_om_pc1.copy_(anchor["anc_om_pc1"])
        ens.anc_om_weight.copy_(anchor["anc_om_weight"])
        ens.anc_mu_mu.copy_(anchor["anc_mu_mu"])
        ens.anc_centroid.copy_(anchor["anc_centroid"])
        ens.anc_protos.copy_(anchor["anc_protos"])
        ens.anc_mu.copy_(anchor["anc_mu"])
        ens.anc_sd.copy_(anchor["anc_sd"])
        ens.anc_proto_weight.copy_(anchor["anc_proto_weight"])
        ens.anc_proto_tau.copy_(anchor["anc_proto_tau"])
        ens.fam_mu.copy_(anchor["fam_mu"])
        ens.fam_sd.copy_(anchor["fam_sd"])
        if variant.gated_anchor:
            with torch.no_grad():
                ens.use_anchor.fill_(0.0)
                ens.gate_mode.fill_(0.0)
                raw_head = ens.predict(feats.omar, feats.mulan, **pred_kw)["members"]
            h_mu = raw_head.mean(0)
            h_sd = raw_head.std(0) + 1e-6
            z_head = (raw_head - h_mu) / h_sd
            unc = z_head.std(dim=1, unbiased=False)
            ens.head_mu.copy_(h_mu)
            ens.head_sd.copy_(h_sd)
            ens.unc_mu.fill_(float(unc.mean().item()))
            ens.unc_sd.fill_(float(unc.std().item()) + 1e-6)
            ens.gate_min.fill_(float(variant.gate_min))
            ens.gate_max.fill_(float(variant.gate_max))
            ens.gate_bias.fill_(float(variant.gate_bias))
            ens.gate_fam_w.fill_(float(variant.gate_fam_w))
            ens.gate_unc_w.fill_(float(variant.gate_unc_w))
            ens.use_anchor.fill_(1.0)
            ens.gate_mode.fill_(1.0)
    with torch.no_grad():
        raw = ens.predict(feats.omar, feats.mulan, **pred_kw)["members"]
    ens.register_buffer("cal_mu", raw.mean(0))
    ens.register_buffer("cal_sd", raw.std(0) + 1e-6)
    return ens


@torch.no_grad()
def ensemble_scores(
    ens: TasteEnsemble,
    omar: torch.Tensor,
    mulan: torch.Tensor,
    device: str | None = None,
    *,
    omar_stems: torch.Tensor | None = None,
    stem_active: torch.Tensor | None = None,
    dynamics: torch.Tensor | None = None,
    cf_emb: torch.Tensor | None = None,
    artist_cf_emb: torch.Tensor | None = None,
    artist_cf_mask: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    if omar.shape[0] == 0:
        e = np.zeros(0)
        return {"mean": e, "std": e, "section_att": np.zeros((0, 3)), "section_scores": np.zeros((0, 3)),
                "emb": np.zeros((0, 1)), "members": e, "max_veto": e, "h_surv": e, "h_sticky": e}
    dev = resolve_device(device) if device else "cpu"
    orig_dev = next(ens.parameters()).device
    if str(orig_dev) != dev:
        ens = ens.to(dev)
    res = ens.predict(
        omar.to(dev),
        mulan.to(dev),
        omar_stems=omar_stems.to(dev) if omar_stems is not None else None,
        stem_active=stem_active.to(dev) if stem_active is not None else None,
        dynamics=dynamics.to(dev) if dynamics is not None else None,
        cf_emb=cf_emb.to(dev) if cf_emb is not None else None,
        artist_cf_emb=artist_cf_emb.to(dev) if artist_cf_emb is not None else None,
        artist_cf_mask=artist_cf_mask.to(dev) if artist_cf_mask is not None else None,
    )
    z = (res["members"] - ens.cal_mu) / ens.cal_sd
    out = {
        "mean": z.mean(1).cpu().numpy(),
        "std": z.std(1).cpu().numpy(),
        "section_att": res["section_att"].cpu().numpy(),
        "section_scores": res["section_scores"].cpu().numpy(),
        "emb": res["emb"].cpu().numpy(),
        "members": z.cpu().numpy(),
        "max_veto": res["max_veto"].cpu().numpy(),
        "h_surv": res["h_surv"].cpu().numpy(),
        "h_sticky": res["h_sticky"].cpu().numpy(),
    }
    if str(orig_dev) != dev:
        ens.to(orig_dev)
    return out


def save_ensemble(ens: TasteEnsemble, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": ens.state_dict(), "kw": ens.kw, "anchor_protos": ens.anchor_protos,
                "arch": getattr(ens, "arch", "perceiver"), "n": len(ens.members), "meta": meta}, path)


def load_ensemble(path: Path) -> tuple[TasteEnsemble, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ens = TasteEnsemble(n_members=ck["n"], anchor_protos=ck.get("anchor_protos", 8),
                        arch=ck.get("arch", "perceiver"), **ck["kw"])
    ens.register_buffer("cal_mu", torch.zeros(ck["n"]))
    ens.register_buffer("cal_sd", torch.ones(ck["n"]))
    missing, unexpected = ens.load_state_dict(ck["state"], strict=False)
    allowed_missing = {"anc_om_pc1", "anc_om_weight", "anc_om_pc1_shrink", "anc_mu_mu"}
    if unexpected or (set(missing) - allowed_missing):
        raise RuntimeError(f"incompatible ensemble checkpoint: missing={missing}, unexpected={unexpected}")
    ens.eval()
    return ens, ck["meta"]


def train_production(cfg: Config, variant_name: str = "full", train_session: bool = False) -> dict:
    """train on all history up to now (+ Quod Libet plays/skips + implicit/explicit feedback) and score every embedded item."""
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    store = load_store(cfg.path("paths.embeddings_dir"))
    uni = build_universe(cfg, store)
    cutoff = int(time.time()) + 1
    lab = make_labels(cfg, uni, cutoff)
    variant = VARIANTS[variant_name]
    if variant.pu_debias:
        lab = make_pu_labels(cfg, store, lab)
    dev = _device(cfg)

    projector = None
    proj_meta = None
    cf_emb_train = None
    ac_emb_train = None
    ac_msk_train = None
    if variant.use_cf_projector or variant.use_acarec:
        from eigenrhythm.model.taste_projector import (
            build_acarec_artist_embeddings,
            project_store,
            save_projector,
            train_taste_projector,
        )
        projector, proj_meta = train_taste_projector(
            cfg.path("paths.db"), store, device=dev, use_stems=store.has_v2
        )
        if projector is not None:
            save_projector(projector, cfg.path("paths.models_dir") / "taste_projector.pt", proj_meta)
            all_k = list(store.keys)
            all_cf = project_store(projector, store, all_k, device=dev)
            cf_map = {k: all_cf[i] for i, k in enumerate(all_k)}
            cf_emb_train = torch.from_numpy(np.stack([cf_map[k] for k in lab.train_keys]))
            if variant.use_acarec:
                ac_arr, ac_msk = build_acarec_artist_embeddings(cfg.path("paths.db"), lab.train_keys, cf_map)
                ac_emb_train = torch.from_numpy(ac_arr)
                ac_msk_train = torch.from_numpy(ac_msk)

    feats = Feats(
        store,
        lab.train_keys,
        use_temporal=bool(variant.use_temporal and store.has_v2),
        use_stems=bool(variant.use_stems and store.has_v2),
        cf_emb=cf_emb_train if variant.use_cf_projector else None,
        artist_cf_emb=ac_emb_train,
        artist_cf_mask=ac_msk_train,
    )
    ens = train_ensemble(cfg, feats, lab, variant, verbose=True)
    version = time.strftime("%Y%m%d-%H%M%S")
    meta = {
        "version": version,
        "variant": asdict(variant),
        "n_train_items": len(lab.train_keys),
        "n_played": int(np.isfinite(lab.actr).sum()),
        "n_ql_played": int((lab.ql_plays > 0).sum()),
        "n_ql_skip_neg": int((lab.skip_penalty > 0).sum()),
        "n_hard_neg": int(lab.hard_neg.sum()),
        "n_session_pairs": len(lab.session_pairs),
        "has_v2": bool(store.has_v2),
        "projector": proj_meta,
        "params": n_params(ens),
        "seconds": round(time.time() - t0),
    }
    path = cfg.path("paths.models_dir") / "taste_ensemble.pt"
    save_ensemble(ens, path, meta)
    from eigenrhythm.model.recommend import score_all
    meta["scored"] = score_all(cfg, ens, store, version, projector=projector)

    if train_session:
        emb_p = cfg.path("paths.models_dir") / "taste_emb.npy"
        keys_p = cfg.path("paths.models_dir") / "taste_emb_keys.json"
        if emb_p.exists() and keys_p.exists():
            from eigenrhythm.model.session import (
                build_chronological_sequences,
                save_session_encoder,
                train_session_encoder,
            )
            emb_keys = json.loads(keys_p.read_text())
            emb_mat = np.load(emb_p).astype(np.float32)
            k2i = {k: i for i, k in enumerate(emb_keys)}
            gap_s = int(cfg.get("listening.session_gap_minutes", 30)) * 60
            tr_seq, _ = build_chronological_sequences(uni, k2i, cutoff=cutoff, session_gap_s=gap_s)
            sess_m, sess_info = train_session_encoder(emb_mat, tr_seq, device=dev)
            if sess_m is not None:
                save_session_encoder(sess_m, cfg.path("paths.models_dir") / "session_encoder.pt", sess_info)
            meta["session_encoder"] = sess_info

    (cfg.path("paths.models_dir") / "taste_ensemble.json").write_text(json.dumps(meta, indent=2))
    return meta
