"""training: weighted bradley-terry ranking + in-album hard negatives + session InfoNCE + ACT-R regression
+ artist GRL, for each member of a 5-member deep ensemble. runs on cpu in minutes (rocm optional)."""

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

from music_discovery.config import Config
from music_discovery.model.data import EmbeddingStore, SplitLabels, build_universe, load_store, make_labels
from music_discovery.model.perceiver import TasteEnsemble, TasteMember, n_params

log = logging.getLogger(__name__)


@dataclass
class Variant:
    name: str = "full"
    hard_negatives: bool = True
    actr_weighting: bool = True
    actr_regression: bool = True
    infonce: bool = True
    grl: bool = True
    use_mulan: bool = True
    hn_fraction: float = 0.05
    infonce_weight: float = 0.05
    actr_weight: float = 0.1
    grl_weight: float = 0.02
    grl_lambda_max: float = 0.15


VARIANTS = {
    "mil": Variant("mil", hard_negatives=False, actr_weighting=False, actr_regression=False, infonce=False, grl=False),
    "full": Variant("full"),
    "full-no-hardneg": Variant("full-no-hardneg", hard_negatives=False),
    "full-no-infonce": Variant("full-no-infonce", infonce=False),
    "full-no-grl": Variant("full-no-grl", grl=False),
    "full-no-actr": Variant("full-no-actr", actr_weighting=False, actr_regression=False),
}


class Feats:
    """dense float32 tensors for a subset of store rows."""

    def __init__(self, store: EmbeddingStore, keys: list[str]):
        rows = store.rows(keys)
        self.omar = torch.from_numpy(store.omar[rows].astype(np.float32))
        self.mulan = torch.from_numpy(store.mulan[rows].astype(np.float32))

    def __len__(self):
        return self.omar.shape[0]


def _device(cfg: Config) -> str:
    d = cfg.get("model.device", "cpu")
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return d


def train_member(cfg: Config, feats: Feats, lab: SplitLabels, variant: Variant, seed: int,
                 epochs: int | None = None, verbose: bool = False) -> TasteMember:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _device(cfg)
    dim = int(cfg.get("model.dim", 256))
    model = TasteMember(dim=dim, prototypes=int(cfg.get("model.prototypes", 12)), n_artists=lab.n_artists,
                        dropout=float(cfg.get("model.dropout", 0.45)),
                        use_mulan=variant.use_mulan, n_groups=feats.omar.shape[2], omar_dim=feats.omar.shape[3],
                        mulan_dim=feats.mulan.shape[2]).to(dev)
    om, mu = feats.omar.to(dev), feats.mulan.to(dev)
    A = lab.actr.copy()
    played = np.where(np.isfinite(A))[0]
    if len(played) < 5:
        raise ValueError("not enough played items to train")
    a_min = A[played].min()
    A_f = np.where(np.isfinite(A), A, a_min - 1.0)  # unplayed sits below every played item
    z_mu, z_sd = A[played].mean(), A[played].std() + 1e-6
    by_source = {s: np.where(lab.source == s)[0] for s in np.unique(lab.source)}
    src_pool = [by_source[s] for s in sorted(by_source)]
    src_rank = {s: n for n, s in enumerate(sorted(by_source))}
    played_src = np.array([src_rank[s] for s in lab.source[played]])
    hn_pairs = None
    if variant.hard_negatives and lab.hn_pairs:
        # keep only pairs where the heavily-played sibling actually outranks the hard negative in ACT-R
        valid_hn = [(a, b) for a, b in lab.hn_pairs if A_f[a] > A_f[b] + 1e-6]
        if valid_hn:
            hn_pairs = np.array(valid_hn, dtype=np.int64)
    sp = lab.session_pairs if variant.infonce else []
    sp_idx = np.array([(a, b) for a, b, _ in sp]) if sp else None
    sp_w = np.array([w for _, _, w in sp]) if sp else None
    if sp_w is not None:
        sp_w = sp_w / sp_w.sum()
    B = int(cfg.get("model.batch_size", 256))
    E = epochs or int(cfg.get("model.epochs", 20))
    steps_per_epoch = max(4, len(played) // B)
    total = E * steps_per_epoch
    lr = float(cfg.get("model.lr", 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("model.weight_decay", 0.2)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.15)
    A_t = torch.tensor(A_f, dtype=torch.float32, device=dev)
    art = torch.tensor(lab.artist_ids, device=dev)
    model.train()
    for step in range(total):
        # ---- pairs: a played item vs a random item from the same audio source, ordered by activation
        ii = rng.integers(0, len(played), B)
        i = played[ii]
        j = np.empty(B, dtype=np.int64)
        for sr, pool in enumerate(src_pool):
            msk = played_src[ii] == sr
            j[msk] = pool[rng.integers(0, len(pool), int(msk.sum()))]
        if hn_pairs is not None:
            n_hn = int(B * variant.hn_fraction)
            pick = hn_pairs[rng.integers(0, len(hn_pairs), n_hn)]
            i[:n_hn], j[:n_hn] = pick[:, 0], pick[:, 1]
        hi = np.where(A_f[i] >= A_f[j], i, j)
        lo = np.where(A_f[i] >= A_f[j], j, i)
        keep = A_f[hi] > A_f[lo] + 1e-6
        hi, lo = hi[keep], lo[keep]
        idx = np.concatenate([hi, lo])
        o, m = om[idx], mu[idx]
        if model.training:
            o = o + 0.05 * torch.randn_like(o)
            m = m + 0.05 * torch.randn_like(m)
        lam = variant.grl_lambda_max * (2 / (1 + math.exp(-10 * step / total)) - 1) if variant.grl else 0.0
        out = model(o, m, grl_lambda=lam)
        s_hi, s_lo = out["score"][: len(hi)], out["score"][len(hi):]
        if variant.actr_weighting:
            w = (A_t[hi] - A_t[lo]).clamp(0.05, 4.0)
            w = w / w.mean()
        else:
            w = torch.ones(len(hi), device=dev)
        loss = (w * F.softplus(-(s_hi - s_lo))).mean()
        if variant.actr_regression:
            pmask = torch.tensor(np.isfinite(A[idx]), device=dev)
            if pmask.any():
                target = (A_t[idx] - float(z_mu)) / float(z_sd)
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
            # mask off-diagonal false negatives where the same item appears in another sampled pair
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
    cfg, feats, lab, variant, seed, epochs, threads = args
    torch.set_num_threads(threads)
    return train_member(cfg, feats, lab, variant, seed, epochs).state_dict()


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
    kw = {"dim": int(cfg.get("model.dim", 256)), "prototypes": int(cfg.get("model.prototypes", 12)),
          "n_artists": lab.n_artists, "dropout": float(cfg.get("model.dropout", 0.45)),
          "use_mulan": variant.use_mulan, "n_groups": int(feats.omar.shape[2]),
          "omar_dim": int(feats.omar.shape[3]), "mulan_dim": int(feats.mulan.shape[2])}
    workers = min(n, int(cfg.get("model.parallel_members", 5)))
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        import os
        threads = max(1, (os.cpu_count() or 8) // workers)
        # spawn, not fork: forking after torch has started its openmp pool deadlocks the children
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            states = list(ex.map(_member_worker, [(cfg, norm_feats, lab, variant, seed0 + 101 * k, epochs, threads)
                                                  for k in range(n)]))
        members = []
        for st in states:
            m = TasteMember(**kw)
            m.load_state_dict(st)
            m.eval()
            members.append(m)
    else:
        members = [train_member(cfg, norm_feats, lab, variant, seed0 + 101 * k, epochs, verbose) for k in range(n)]
    log.info("trained %s ensemble (%d members) in %.0fs", variant.name, n, time.time() - t)
    ens = TasteEnsemble(n_members=0, **kw)
    ens.members = torch.nn.ModuleList(members)
    ens.om_mu.copy_(om_mu)
    ens.om_sd.copy_(om_sd)
    ens.mu_mu.copy_(mu_mu)
    ens.mu_sd.copy_(mu_sd)
    # calibration: z-normalise every member on the training population so members are comparable
    with torch.no_grad():
        raw = ens.predict(feats.omar, feats.mulan)["members"]
    ens.register_buffer("cal_mu", raw.mean(0))
    ens.register_buffer("cal_sd", raw.std(0) + 1e-6)
    return ens


@torch.no_grad()
def ensemble_scores(ens: TasteEnsemble, omar: torch.Tensor, mulan: torch.Tensor) -> dict[str, np.ndarray]:
    if omar.shape[0] == 0:
        e = np.zeros(0)
        return {"mean": e, "std": e, "section_att": np.zeros((0, 3)), "emb": np.zeros((0, 1)), "members": e}
    res = ens.predict(omar, mulan)
    z = (res["members"] - ens.cal_mu) / ens.cal_sd
    return {"mean": z.mean(1).numpy(), "std": z.std(1).numpy(), "section_att": res["section_att"].numpy(),
            "emb": res["emb"].numpy(), "members": z.numpy()}


def save_ensemble(ens: TasteEnsemble, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": ens.state_dict(), "kw": ens.kw, "n": len(ens.members), "meta": meta}, path)


def load_ensemble(path: Path) -> tuple[TasteEnsemble, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ens = TasteEnsemble(n_members=ck["n"], **ck["kw"])
    ens.register_buffer("cal_mu", torch.zeros(ck["n"]))
    ens.register_buffer("cal_sd", torch.ones(ck["n"]))
    ens.load_state_dict(ck["state"])
    ens.eval()
    return ens, ck["meta"]


def train_production(cfg: Config, variant_name: str = "full") -> dict:
    """train on all history up to now (+ explicit feedback) and score every embedded item."""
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
            "n_played": int(np.isfinite(lab.actr).sum()), "n_hard_neg": int(lab.hard_neg.sum()),
            "n_session_pairs": len(lab.session_pairs), "params": n_params(ens), "seconds": round(time.time() - t0)}
    path = cfg.path("paths.models_dir") / "taste_ensemble.pt"
    save_ensemble(ens, path, meta)
    from music_discovery.model.recommend import score_all
    meta["scored"] = score_all(cfg, ens, store, version)
    (cfg.path("paths.models_dir") / "taste_ensemble.json").write_text(json.dumps(meta, indent=2))
    return meta
