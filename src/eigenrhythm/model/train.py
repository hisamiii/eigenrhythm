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
    # alias `full` -> active production default
    "full": Variant("full", hard_negatives=False, infonce=False, grl=False,
                    graded_intensity=True, residual_anchor=True, multi_aspect=False, use_skips=True,
                    gated_anchor=True, train_with_anchor=False,
                    gate_min=0.20, gate_max=0.85, gate_bias=0.10, gate_fam_w=0.90, gate_unc_w=0.90,
                    dropout=0.45, weight_decay=0.20, noise_std=0.07, member_subsample=1.0,
                    preview_aug_prob=0.25, preview_aug_jitter=0.05),
}


def apply_preview_domain_aug(
    omar: torch.Tensor,
    mulan: torch.Tensor,
    prob: float = 0.30,
    jitter_std: float = 0.08,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """30s-preview domain-gap augmentation: with probability `prob` per item, replace all S sections
    with jittered copies of one randomly chosen section so full-song multi-section training transfers
    cleanly to 30s preview clips whose 3 windows are near-identical."""
    if prob <= 0.0 or omar.shape[0] == 0 or omar.shape[1] <= 1:
        return omar, mulan
    B, S = omar.shape[0], omar.shape[1]
    dev = omar.device
    mask = torch.rand(B, device=dev, generator=generator) < prob
    if not mask.any():
        return omar, mulan
    o_out = omar.clone()
    m_out = mulan.clone()
    sel = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    sec_idx = torch.randint(0, S, (sel.shape[0],), device=dev, generator=generator)
    o_rep = omar[sel, sec_idx].unsqueeze(1).expand(-1, S, -1, -1).clone()
    m_rep = mulan[sel, sec_idx].unsqueeze(1).expand(-1, S, -1).clone()
    if jitter_std > 0.0:
        o_noise = torch.empty_like(o_rep).normal_(0.0, jitter_std, generator=generator)
        m_noise = torch.empty_like(m_rep).normal_(0.0, jitter_std, generator=generator)
        o_rep = o_rep + o_noise
        m_rep = m_rep + m_noise
    o_out[sel] = o_rep
    m_out[sel] = m_rep
    return o_out, m_out


class Feats:
    """dense float32 tensors for a subset of store rows."""

    def __init__(self, store: EmbeddingStore, keys: list[str]):
        rows = store.rows(keys)
        self.omar = torch.from_numpy(store.omar[rows].astype(np.float32))
        self.mulan = torch.from_numpy(store.mulan[rows].astype(np.float32))

    def __len__(self):
        return self.omar.shape[0]


def _device(cfg: Config) -> str:
    return resolve_device(cfg.get("model.device", "auto"))


def fit_frozen_anchor(feats: Feats, lab: SplitLabels, use_mulan: bool = True,
                      k_protos: int = 8, proto_weight: float = 0.25,
                      proto_tau: float = 0.20) -> dict[str, torch.Tensor]:
    """fit calibrated frozen multi-prototype cosine anchor strictly on training items."""
    om_sec = feats.omar.float().mean(dim=2)                        # (N,S,od)
    anc_om_mu = om_sec.mean(dim=(0, 1), keepdim=True)
    anc_om_sd = om_sec.std(dim=(0, 1), keepdim=True) + 1e-6
    om_n = F.normalize((om_sec - anc_om_mu) / anc_om_sd, dim=-1)
    if use_mulan:
        mu_n = F.normalize(feats.mulan.float(), dim=-1)
        v_sec = F.normalize(torch.cat([om_n, mu_n], dim=-1), dim=-1)
    else:
        v_sec = om_n
    v_trk = F.normalize(v_sec.mean(dim=1), dim=-1).numpy()         # (N,D)

    # positive anchor weights: ACT-R recency x repeat volume (falls back cleanly if only intensity exists)
    fin = np.isfinite(lab.actr)
    if fin.any():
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


def train_member(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant, seed: int,
                 epochs: int | None = None, verbose: bool = False,
                 z_anchor: torch.Tensor | None = None) -> TasteMember:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _device(cfg)
    dim = int(cfg.get("model.dim", 256))
    dropout = variant.dropout if variant.dropout is not None else float(cfg.get("model.dropout", 0.45))
    wd = variant.weight_decay if variant.weight_decay is not None else float(cfg.get("model.weight_decay", 0.2))
    model = TasteMember(dim=dim, prototypes=int(cfg.get("model.prototypes", 12)), n_artists=lab.n_artists,
                        dropout=dropout, use_mulan=variant.use_mulan, n_groups=feats.omar.shape[2],
                        omar_dim=feats.omar.shape[3], mulan_dim=feats.mulan.shape[2],
                        multi_aspect=variant.multi_aspect).to(dev)
    om, mu = feats.omar.to(dev), feats.mulan.to(dev)
    use_train_anc = variant.residual_anchor and variant.train_with_anchor and z_anchor is not None
    anc_t = z_anchor.to(dev) if use_train_anc else None

    Y, pos_all, neg_all = _target_signal(lab, variant)
    if len(pos_all) < 5:
        raise ValueError("not enough played items to train")

    # optional per-member subsampling of positives for ensemble diversity
    if variant.member_subsample < 0.999 and len(pos_all) > 20:
        n_sub = max(10, int(len(pos_all) * variant.member_subsample))
        pos_idx = np.sort(rng.choice(pos_all, size=n_sub, replace=False))
    else:
        pos_idx = pos_all

    # sample anchor positives proportional to graded intensity, inverse-sqrt balanced across artists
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

    by_source = {s: np.where(lab.source == s)[0] for s in np.unique(lab.source)}
    pos_by_source = {s: pos_idx[lab.source[pos_idx] == s] for s in np.unique(lab.source)}
    neg_by_source = {s: neg_all[lab.source[neg_all] == s] for s in np.unique(lab.source)}
    src_vals = sorted(by_source)
    src_pool = [by_source[s] for s in src_vals]
    src_pos_pool = [pos_by_source[s] for s in src_vals]
    src_neg_pool = [neg_by_source[s] for s in src_vals]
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
            j_s = pool[rng.integers(0, len(pool), n_m)]
            if variant.graded_intensity:
                # 30% within-played stickiness comparisons (high-repeat vs lower-repeat in same source)
                pp = src_pos_pool[sr]
                if len(pp) >= 4:
                    n_wp = int(n_m * 0.30)
                    j_s[:n_wp] = pp[rng.integers(0, len(pp), n_wp)]
                # 15% explicit/implicit skip-negative comparisons when available in this source
                np_pool = src_neg_pool[sr]
                if len(np_pool) >= 2:
                    n_sk = int(n_m * 0.15)
                    start = min(int(n_m * 0.30), n_m - n_sk)
                    j_s[start:start + n_sk] = np_pool[rng.integers(0, len(np_pool), n_sk)]
            j[msk] = j_s

        if hn_pairs is not None:
            n_hn = int(B * variant.hn_fraction)
            pick = hn_pairs[rng.integers(0, len(hn_pairs), n_hn)]
            i[:n_hn], j[:n_hn] = pick[:, 0], pick[:, 1]

        hi = np.where(Y[i] >= Y[j], i, j)
        lo = np.where(Y[i] >= Y[j], j, i)
        keep = Y[hi] > Y[lo] + 1e-6
        if variant.graded_intensity and variant.cross_artist_unplayed:
            # do not treat unplayed tracks (Y==0) by the SAME artist as negatives: they are often future discoveries
            same_art_unplayed = (Y[lo] == 0.0) & (art_codes[hi] == art_codes[lo])
            keep = keep & (~same_art_unplayed)
        if not keep.any():
            continue
        hi, lo = hi[keep], lo[keep]
        idx = np.concatenate([hi, lo])
        o, m = om[idx], mu[idx]
        if variant.preview_aug_prob > 0.0:
            o, m = apply_preview_domain_aug(o, m, prob=variant.preview_aug_prob, jitter_std=variant.preview_aug_jitter)
        if variant.noise_std > 0:
            o = o + variant.noise_std * torch.randn_like(o)
            m = m + variant.noise_std * torch.randn_like(m)
        lam = variant.grl_lambda_max * (2 / (1 + math.exp(-10 * step / total)) - 1) if variant.grl else 0.0
        with autocast_ctx(dev, cfg.get("model.amp", "auto")):
            out = model(o, m, grl_lambda=lam)
            raw_s = out["score"]
            if anc_t is not None:
                pred = anc_t[idx] + alpha * raw_s
            else:
                pred = raw_s
            s_hi, s_lo = pred[: len(hi)], pred[len(hi):]

            if variant.graded_intensity:
                diff = (Y_t[hi] - Y_t[lo]).clamp(0.1, 8.0)
                top_boost = 1.0 + 0.45 * (Y_t[hi] >= 2.5).float()
                w = (diff ** float(variant.pair_weight_power)) * top_boost
                w = w / (w.mean() + 1e-8)
            elif variant.actr_weighting:
                w = (Y_t[hi] - Y_t[lo]).clamp(0.05, 4.0)
                w = w / (w.mean() + 1e-8)
            else:
                w = torch.ones(len(hi), device=dev)

            loss = (w * F.softplus(-(s_hi - s_lo))).mean()
            if anc_t is not None and variant.residual_l2 > 0:
                loss = loss + variant.residual_l2 * (raw_s ** 2).mean()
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
                ea = model(om[pr[:, 0]], mu[pr[:, 0]])["emb"]
                eb = model(om[pr[:, 1]], mu[pr[:, 1]])["emb"]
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
    cfg, feats, lab, variant, seed, epochs, z_anchor, threads = args
    torch.set_num_threads(threads)
    return train_member(cfg, feats, lab, variant, seed, epochs, z_anchor=z_anchor).state_dict()


def train_ensemble(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant, n: int | None = None,
                   seed0: int | None = None, epochs: int | None = None, verbose: bool = False) -> TasteEnsemble:
    n = n or int(cfg.get("model.ensemble", 5))
    seed0 = int(cfg.get("model.seed", 7)) if seed0 is None else seed0
    t = time.time()
    # fit feature standardisation strictly on training items to remove backbone anisotropy
    om_mu = feats.omar.mean(dim=(0, 1), keepdim=True)
    om_sd = feats.omar.std(dim=(0, 1), keepdim=True) + 1e-6
    mu_mu = feats.mulan.mean(dim=(0, 1), keepdim=True)
    mu_sd = feats.mulan.std(dim=(0, 1), keepdim=True) + 1e-6
    norm_feats = Feats.__new__(Feats)
    norm_feats.omar = (feats.omar - om_mu) / om_sd
    norm_feats.mulan = (feats.mulan - mu_mu) / mu_sd

    anchor = None
    z_anchor = None
    if variant.residual_anchor:
        anchor = fit_frozen_anchor(feats, lab, use_mulan=variant.use_mulan,
                                   k_protos=variant.anchor_protos,
                                   proto_weight=variant.anchor_proto_weight,
                                   proto_tau=variant.anchor_proto_tau)
        z_anchor = anchor["z_train"]

    dropout = variant.dropout if variant.dropout is not None else float(cfg.get("model.dropout", 0.45))
    kw = {"dim": int(cfg.get("model.dim", 256)), "prototypes": int(cfg.get("model.prototypes", 12)),
          "n_artists": lab.n_artists, "dropout": dropout,
          "use_mulan": variant.use_mulan, "n_groups": int(feats.omar.shape[2]),
          "omar_dim": int(feats.omar.shape[3]), "mulan_dim": int(feats.mulan.shape[2]),
          "multi_aspect": variant.multi_aspect}
    dev = _device(cfg)
    workers = 1 if dev != "cpu" else min(n, int(cfg.get("model.parallel_members", 5)))
    if workers > 1:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor
        threads = max(1, (os.cpu_count() or 8) // workers)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            states = list(ex.map(_member_worker, [(cfg, norm_feats, lab, variant, seed0 + 101 * k, epochs,
                                                   z_anchor, threads) for k in range(n)]))
        members = []
        for st in states:
            m = TasteMember(**kw)
            m.load_state_dict(st)
            m.eval()
            members.append(m)
    else:
        members = [train_member(cfg, norm_feats, lab, variant, seed0 + 101 * k, epochs, verbose,
                                z_anchor=z_anchor) for k in range(n)]
    log.info("trained %s ensemble (%d members) in %.0fs", variant.name, n, time.time() - t)
    ens = TasteEnsemble(n_members=0, anchor_protos=variant.anchor_protos, **kw)
    ens.members = torch.nn.ModuleList(members)
    ens.register_buffer("head_mu", torch.zeros(n))
    ens.register_buffer("head_sd", torch.ones(n))
    ens.om_mu.copy_(om_mu)
    ens.om_sd.copy_(om_sd)
    ens.mu_mu.copy_(mu_mu)
    ens.mu_sd.copy_(mu_sd)
    if anchor is not None:
        ens.use_anchor.fill_(1.0)
        ens.residual_alpha.fill_(float(variant.residual_alpha))
        ens.anc_om_mu.copy_(anchor["anc_om_mu"])
        ens.anc_om_sd.copy_(anchor["anc_om_sd"])
        ens.anc_centroid.copy_(anchor["anc_centroid"])
        ens.anc_protos.copy_(anchor["anc_protos"])
        ens.anc_mu.copy_(anchor["anc_mu"])
        ens.anc_sd.copy_(anchor["anc_sd"])
        ens.anc_proto_weight.copy_(anchor["anc_proto_weight"])
        ens.anc_proto_tau.copy_(anchor["anc_proto_tau"])
        ens.fam_mu.copy_(anchor["fam_mu"])
        ens.fam_sd.copy_(anchor["fam_sd"])
        if variant.gated_anchor:
            # calibrate raw head members + training uncertainty strictly on training population
            with torch.no_grad():
                ens.use_anchor.fill_(0.0)
                ens.gate_mode.fill_(0.0)
                raw_head = ens.predict(feats.omar, feats.mulan)["members"]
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
    # calibration: z-normalise every member on the training population so members are comparable
    with torch.no_grad():
        raw = ens.predict(feats.omar, feats.mulan)["members"]
    ens.register_buffer("cal_mu", raw.mean(0))
    ens.register_buffer("cal_sd", raw.std(0) + 1e-6)
    return ens


@torch.no_grad()
def ensemble_scores(ens: TasteEnsemble, omar: torch.Tensor, mulan: torch.Tensor,
                    device: str | None = None) -> dict[str, np.ndarray]:
    if omar.shape[0] == 0:
        e = np.zeros(0)
        return {"mean": e, "std": e, "section_att": np.zeros((0, 3)), "section_scores": np.zeros((0, 3)),
                "emb": np.zeros((0, 1)), "members": e}
    dev = resolve_device(device) if device else "cpu"
    orig_dev = next(ens.parameters()).device
    if str(orig_dev) != dev:
        ens = ens.to(dev)
    res = ens.predict(omar.to(dev), mulan.to(dev))
    z = (res["members"] - ens.cal_mu) / ens.cal_sd
    out = {"mean": z.mean(1).cpu().numpy(), "std": z.std(1).cpu().numpy(),
           "section_att": res["section_att"].cpu().numpy(),
           "section_scores": res["section_scores"].cpu().numpy(),
           "emb": res["emb"].cpu().numpy(), "members": z.cpu().numpy()}
    if str(orig_dev) != dev:
        ens.to(orig_dev)
    return out


def save_ensemble(ens: TasteEnsemble, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": ens.state_dict(), "kw": ens.kw, "anchor_protos": ens.anchor_protos,
                "n": len(ens.members), "meta": meta}, path)


def load_ensemble(path: Path) -> tuple[TasteEnsemble, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ens = TasteEnsemble(n_members=ck["n"], anchor_protos=ck.get("anchor_protos", 8), **ck["kw"])
    ens.register_buffer("cal_mu", torch.zeros(ck["n"]))
    ens.register_buffer("cal_sd", torch.ones(ck["n"]))
    ens.load_state_dict(ck["state"])
    ens.eval()
    return ens, ck["meta"]


def train_production(cfg: Config, variant_name: str = "full") -> dict:
    """train on all history up to now (+ Quod Libet plays/skips + implicit/explicit feedback) and score every embedded item."""
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    store = load_store(cfg.path("paths.embeddings_dir"))
    uni = build_universe(cfg, store)
    cutoff = int(time.time()) + 1
    lab = make_labels(cfg, uni, cutoff)
    feats = Feats(store, lab.train_keys)
    variant = VARIANTS[variant_name]
    ens = train_ensemble(cfg, feats, lab, variant, verbose=True)
    version = time.strftime("%Y%m%d-%H%M%S")
    meta = {"version": version, "variant": asdict(variant), "n_train_items": len(lab.train_keys),
            "n_played": int(np.isfinite(lab.actr).sum()), "n_ql_played": int((lab.ql_plays > 0).sum()),
            "n_ql_skip_neg": int((lab.skip_penalty > 0).sum()),
            "n_hard_neg": int(lab.hard_neg.sum()),
            "n_session_pairs": len(lab.session_pairs), "params": n_params(ens), "seconds": round(time.time() - t0)}
    path = cfg.path("paths.models_dir") / "taste_ensemble.pt"
    save_ensemble(ens, path, meta)
    from eigenrhythm.model.recommend import score_all
    meta["scored"] = score_all(cfg, ens, store, version)
    (cfg.path("paths.models_dir") / "taste_ensemble.json").write_text(json.dumps(meta, indent=2))
    return meta
