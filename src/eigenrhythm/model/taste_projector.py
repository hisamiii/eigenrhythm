"""Universal Global CF-to-Audio+Stem Taste Projector (Stage 5C / Ablation 1).

Distills global multi-user human co-listening geometry (ListenBrainz `similar-recordings` /
`similar-artists` + MusicBrainz indie-label / compilation / release-group / catalog-neighbor
co-occurrence) into a pure audio+stem neural projector using SigLIP + cross-artist InfoNCE.

Critical cold-start & leak-free properties:
  - At inference time, the projector takes ONLY audio + 4-stem + dynamics tensors (ZERO CF edges,
    ZERO artist IDs, ZERO user history). Any brand-new unheard track or cold-start local file
    projects directly into global human co-listening space from its sound alone.
  - When `exclude_artists` is provided (e.g. unseen-artist holdout eval), every track/candidate
    belonging to those held-out artists is completely excluded from both positive pairs and in-batch
    negatives during projector training, guaranteeing 100% honest cold-start transfer.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.db import connect
from eigenrhythm.model.data import EmbeddingStore, primary_artist
from eigenrhythm.model.whitening import fit_whiten_matrix
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists

log = logging.getLogger(__name__)


class GlobalTasteProjector(nn.Module):
    """Multi-stem + hierarchical-layer audio projector into global CF co-listening space."""

    def __init__(
        self,
        omar_dim: int = 1024,
        n_groups: int = 3,
        mulan_dim: int = 512,
        n_stems: int = 4,
        dynamics_dim: int = 16,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.30,
        use_stems: bool = True,
    ):
        super().__init__()
        self.omar_dim = omar_dim
        self.n_groups = n_groups
        self.mulan_dim = mulan_dim
        self.n_stems = n_stems
        self.dynamics_dim = dynamics_dim
        self.proj_dim = proj_dim
        self.use_stems = use_stems

        # Hierarchical depth-group fusion for full mix
        self.mix_gn = nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
        self.mix_glogits = nn.Parameter(torch.zeros(n_groups))
        self.mulan_ln = nn.LayerNorm(mulan_dim)
        self.mix_branch = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(omar_dim * 2 + mulan_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

        # Factorized 4-stem branches (drums, bass, other, vocals) with active-stem gating
        if use_stems:
            self.stem_gn = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(omar_dim) for _ in range(n_groups)])
                for _ in range(n_stems)
            ])
            self.stem_glogits = nn.Parameter(torch.zeros(n_stems, n_groups))
            stem_d = proj_dim // 2
            self.stem_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(omar_dim, stem_d),
                    nn.LayerNorm(stem_d),
                    nn.GELU(),
                )
                for _ in range(n_stems)
            ])
            self.stem_fuse = nn.Sequential(
                nn.Linear(n_stems * stem_d + n_stems, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, proj_dim),
            )
            self.dyn_branch = nn.Sequential(
                nn.LayerNorm(dynamics_dim * 2),
                nn.Linear(dynamics_dim * 2, proj_dim // 2),
                nn.GELU(),
                nn.Linear(proj_dim // 2, proj_dim),
            )
            self.branch_gate = nn.Linear(proj_dim * 3, 3)

        self.out_head = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(proj_dim, proj_dim),
        )
        # Learnable SigLIP temperature & bias + spectral PureSVD/ELSA alignment head
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-2.0))
        self.svd_dim = 64
        self.svd_head = nn.Linear(proj_dim, self.svd_dim, bias=False)

        # Feature standardisation buffers (fitted strictly on training items)
        self.register_buffer("om_mu", torch.zeros(1, 1, n_groups, omar_dim))
        self.register_buffer("om_sd", torch.ones(1, 1, n_groups, omar_dim))
        self.register_buffer("mu_mu", torch.zeros(1, 1, mulan_dim))
        self.register_buffer("mu_sd", torch.ones(1, 1, mulan_dim))
        self.register_buffer("st_mu", torch.zeros(1, 1, n_stems, n_groups, omar_dim))
        self.register_buffer("st_sd", torch.ones(1, 1, n_stems, n_groups, omar_dim))
        self.register_buffer("dyn_mu", torch.zeros(1, 1, dynamics_dim))
        self.register_buffer("dyn_sd", torch.ones(1, 1, dynamics_dim))

    def forward(
        self,
        omar: torch.Tensor,
        mulan: torch.Tensor,
        omar_stems: torch.Tensor | None = None,
        stem_active: torch.Tensor | None = None,
        dynamics: torch.Tensor | None = None,
        *,
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        """Encode audio+stems+dynamics -> L2-normalized (B, proj_dim) in global CF taste space.

        When `noise_std > 0` during training, adds Gaussian jitter strictly AFTER per-modality
        standardization so low-variance inputs like raw MuQ-MuLan (std~0.0435) are not drowned out.
        """
        if omar.ndim == 5:
            # (B, S, K, G, C) -> mean over K temporal sub-tokens for track summary
            omar = omar.float().mean(dim=2)
        else:
            omar = omar.float()
        mulan = mulan.float()

        om_n = (omar - self.om_mu) / self.om_sd
        mu_n = (mulan - self.mu_mu) / self.mu_sd
        if self.training and noise_std > 0.0:
            om_n = om_n + float(noise_std) * torch.randn_like(om_n)
            mu_n = mu_n + float(noise_std) * torch.randn_like(mu_n)

        # Mix hierarchical depth fusion: mean + max over sections captures both texture & peak drop
        w_m = torch.softmax(self.mix_glogits, dim=0)
        g_m = torch.stack([ln(om_n[:, :, i]) for i, ln in enumerate(self.mix_gn)], dim=2)
        mix_sec = (g_m * w_m.view(1, 1, -1, 1)).sum(dim=2)  # (B, S, C)
        mix_mean = mix_sec.mean(dim=1)
        mix_max = mix_sec.max(dim=1).values
        mu_vec = self.mulan_ln(mu_n.mean(dim=1))
        h_mix = self.mix_branch(torch.cat([mix_mean, mix_max, mu_vec], dim=-1))

        if self.use_stems and omar_stems is not None and stem_active is not None:
            st = (omar_stems.float() - self.st_mu) / self.st_sd  # (B, S, 4, G, C)
            if self.training and noise_std > 0.0:
                st = st + float(noise_std) * torch.randn_like(st)
            act = stem_active.float()                            # (B, S, 4)
            # Collapse S sections via active-masked mean BEFORE per-stem linear projections (3x faster)
            a_exp = act.unsqueeze(-1).unsqueeze(-1)              # (B, S, 4, 1, 1)
            s_denom = a_exp.sum(dim=1).clamp(min=1.0)            # (B, 4, 1, 1)
            st_mean = (st * a_exp).sum(dim=1) / s_denom          # (B, 4, G, C)
            stem_present = (act.sum(dim=1) > 0).float()          # (B, 4)
            stem_vecs = []
            for s_idx in range(self.n_stems):
                ws = torch.softmax(self.stem_glogits[s_idx], dim=0)
                gs = torch.stack(
                    [ln(st_mean[:, s_idx, gi]) for gi, ln in enumerate(self.stem_gn[s_idx])],
                    dim=1,
                )                                                # (B, G, C)
                s_pool = (gs * ws.view(1, -1, 1)).sum(dim=1)     # (B, C)
                stem_vecs.append(self.stem_projs[s_idx](s_pool) * stem_present[:, s_idx : s_idx + 1])
            presence_frac = act.mean(dim=1)                      # (B, 4)
            h_stem = self.stem_fuse(torch.cat(stem_vecs + [presence_frac], dim=-1))

            if dynamics is not None:
                dn = (dynamics.float() - self.dyn_mu) / self.dyn_sd
                dn_feat = torch.cat([dn.mean(dim=1), dn.max(dim=1).values], dim=-1)
                h_dyn = self.dyn_branch(dn_feat)
            else:
                h_dyn = torch.zeros_like(h_mix)

            gates = torch.softmax(self.branch_gate(torch.cat([h_mix, h_stem, h_dyn], dim=-1)), dim=-1)
            h = gates[:, 0:1] * h_mix + gates[:, 1:2] * h_stem + gates[:, 2:3] * h_dyn
        else:
            h = h_mix

        z = h + self.out_head(h)
        return F.normalize(z, dim=-1)


@dataclass
class CFPairDataset:
    keys: list[str]
    artist_of: list[str]
    pairs: np.ndarray        # (M, 2) int64 indices into `keys`
    weights: np.ndarray      # (M,) float32
    pair_counts: dict[str, int]


def build_cf_pairs(
    db_path: str | Path,
    store: EmbeddingStore,
    *,
    exclude_artists: set[str] | None = None,
    allowed_keys: set[str] | None = None,
    max_pairs_per_edge: int = 3,
    seed: int = 7,
) -> CFPairDataset:
    """Assemble cross-artist global co-listening + label/comp co-occurrence training pairs.

    Zero personal listening history is read here: pairs come strictly from global catalog edges
    (`lb_similar_recordings`, `lb_similar_artists`, `graph_edges`). Any artist in `exclude_artists`
    is completely excluded from both `keys` and `pairs` for leak-free cold-start evaluation.
    """
    exclude = {norm_artist(a) for a in (exclude_artists or set()) if a}
    rng = np.random.default_rng(seed)
    con = connect(db_path)

    # 1. Index every eligible embedded item (tracks + candidates) by artist and (artist, title)
    eligible_keys: list[str] = []
    artist_of: list[str] = []
    by_artist: dict[str, list[int]] = defaultdict(list)
    by_pair: dict[tuple[str, str], list[int]] = defaultdict(list)

    def _register(key: str, raw_artist: str | None, raw_title: str | None, extra_artist: str | None = None):
        if not store.has(key):
            return
        if allowed_keys is not None and key not in allowed_keys:
            return
        pa = primary_artist(raw_artist or extra_artist)
        if not pa or len(pa) < 2:
            return
        aset = set(split_artists(raw_artist)) | ({pa} if pa else set())
        if extra_artist:
            aset |= set(split_artists(extra_artist))
        if exclude and (pa in exclude or bool(aset & exclude)):
            return
        idx = len(eligible_keys)
        eligible_keys.append(key)
        artist_of.append(pa)
        for a in aset:
            if a and len(a) >= 2:
                by_artist[a].append(idx)
        nt = norm_title(raw_title)
        if nt:
            by_pair[(pa, nt)].append(idx)

    for r in con.execute("SELECT id, artist, album_artist, title FROM tracks ORDER BY id"):
        _register(f"track:{r['id']}", r["artist"], r["title"], r["album_artist"])
    for r in con.execute("SELECT id, artist, title FROM candidates ORDER BY id"):
        _register(f"candidate:{r['id']}", r["artist"], r["title"])

    pair_w: dict[tuple[int, int], float] = {}
    counts = defaultdict(int)

    def _add(i: int, j: int, w: float, kind: str):
        if i == j or artist_of[i] == artist_of[j]:
            return
        a, b = (i, j) if i < j else (j, i)
        prev = pair_w.get((a, b))
        if prev is None:
            pair_w[(a, b)] = float(w)
            counts[kind] += 1
        elif w > prev:
            pair_w[(a, b)] = float(w)

    # 2. ListenBrainz global similar-recordings (strongest track-level human CF signal)
    for r in con.execute("SELECT ref_artist, ref_title, sim_artist, sim_title, score FROM lb_similar_recordings"):
        ra, rt = r["ref_artist"], r["ref_title"]
        sa, st = r["sim_artist"], r["sim_title"]
        if ra in exclude or sa in exclude:
            continue
        ia_list = by_pair.get((ra, rt), [])
        ib_list = by_pair.get((sa, st), [])
        if ia_list and ib_list:
            w = min(4.0, 2.2 + 0.6 * math.log1p(float(r["score"] or 1.0)))
            for ia in ia_list[:2]:
                for ib in ib_list[:2]:
                    _add(ia, ib, w, "lb_recording")

    # 3. ListenBrainz global similar-artists (multi-user session co-listening across artists)
    for r in con.execute("SELECT ref_artist, sim_artist, score FROM lb_similar_artists"):
        ra, sa = r["ref_artist"], r["sim_artist"]
        if not ra or not sa or ra == sa or ra in exclude or sa in exclude:
            continue
        ia_list = by_artist.get(ra)
        ib_list = by_artist.get(sa)
        if not ia_list or not ib_list:
            continue
        w = min(3.0, 1.5 + 0.35 * math.log1p(float(r["score"] or 1.0)))
        n_samp = min(max_pairs_per_edge, len(ia_list), len(ib_list))
        pick_a = rng.choice(ia_list, size=n_samp, replace=False)
        pick_b = rng.choice(ib_list, size=n_samp, replace=False)
        for ia, ib in zip(pick_a, pick_b):
            _add(int(ia), int(ib), w, "lb_artist")

    # 4. Catalog graph_edges: label, compilation, release_group, peer_folder, catalog neighbor
    by_entity: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in con.execute("SELECT src_artist, edge_type, target, weight FROM graph_edges"):
        sa, et, tgt, w = r["src_artist"], r["edge_type"], r["target"], float(r["weight"] or 1.0)
        if sa in exclude or sa not in by_artist:
            continue
        if et == "neighbor":
            if tgt in exclude or tgt not in by_artist or tgt == sa:
                continue
            ia_list = by_artist[sa]
            ib_list = by_artist[tgt]
            ia = int(rng.choice(ia_list))
            ib = int(rng.choice(ib_list))
            _add(ia, ib, min(0.9, 0.35 * w), "graph_neighbor")
        else:
            by_entity[(et, tgt)].append(sa)

    con.close()

    # Expand shared indie labels / compilations / release-groups / peer folders into cross-artist pairs
    type_w = {"compilation": 0.75, "release_group": 1.1, "label": 0.90, "peer_folder": 0.95}
    for (et, _tgt), arts in by_entity.items():
        uniq_a = sorted(set(arts))
        if len(uniq_a) < 2 or len(uniq_a) > 60:
            continue
        w_base = type_w.get(et, 0.65) / math.sqrt(max(len(uniq_a) - 1, 1) / 3.0 + 1.0)
        n_a = len(uniq_a)
        all_e = [(i, j) for i in range(n_a) for j in range(i + 1, n_a)]
        if len(all_e) > 18:
            sel = rng.choice(len(all_e), size=18, replace=False)
            all_e = [all_e[k] for k in sel]
        for i, j in all_e:
            ia = int(rng.choice(by_artist[uniq_a[i]]))
            ib = int(rng.choice(by_artist[uniq_a[j]]))
            _add(ia, ib, w_base, f"graph_{et}")

    if pair_w:
        pairs = np.array(list(pair_w.keys()), dtype=np.int64)
        weights = np.array(list(pair_w.values()), dtype=np.float32)
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
        weights = np.zeros((0,), dtype=np.float32)

    return CFPairDataset(eligible_keys, artist_of, pairs, weights, dict(counts))


def _load_projector_tensors(store: EmbeddingStore, keys: list[str], use_stems: bool) -> dict[str, torch.Tensor]:
    rows = store.rows(keys)
    out = {
        "omar": torch.from_numpy(store.omar[rows].astype(np.float32)),
        "mulan": torch.from_numpy(store.mulan[rows].astype(np.float32)),
    }
    if use_stems and store.has_v2:
        v2 = store.get_v2_arrays(keys, fields=("omar_stems", "stem_active", "dynamics"))
        out["omar_stems"] = torch.from_numpy(v2["omar_stems"].astype(np.float16))
        out["stem_active"] = torch.from_numpy(v2["stem_active"].astype(bool))
        out["dynamics"] = torch.from_numpy(v2["dynamics"].astype(np.float32))
    else:
        out["omar_stems"] = None
        out["stem_active"] = None
        out["dynamics"] = None
    return out


def train_taste_projector(
    db_path: str | Path,
    store: EmbeddingStore,
    *,
    exclude_artists: set[str] | None = None,
    allowed_keys: set[str] | None = None,
    proj_dim: int = 256,
    epochs: int = 18,
    batch_size: int = 192,
    lr: float = 8e-4,
    weight_decay: float = 0.08,
    device: str = "cpu",
    seed: int = 7,
    use_stems: bool = True,
    min_pairs: int = 8,
) -> tuple[GlobalTasteProjector | None, dict]:
    """Train the leak-free Global CF-to-Audio+Stem Taste Projector with SigLIP + InfoNCE."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ds = build_cf_pairs(
        db_path, store, exclude_artists=exclude_artists, allowed_keys=allowed_keys, seed=seed
    )
    if len(ds.pairs) < min_pairs:
        log.warning("too few CF pairs (%d); skipping taste projector training", len(ds.pairs))
        return None, {"pairs": len(ds.pairs), "pair_counts": ds.pair_counts, "skipped": True}

    has_stems = bool(use_stems and store.has_v2)
    tens = _load_projector_tensors(store, ds.keys, use_stems=has_stems)

    om_all = tens["omar"]
    mu_all = tens["mulan"]
    st_all = tens["omar_stems"]
    act_all = tens["stem_active"]
    dyn_all = tens["dynamics"]

    model = GlobalTasteProjector(
        omar_dim=int(om_all.shape[3]),
        n_groups=int(om_all.shape[2]),
        mulan_dim=int(mu_all.shape[2]),
        n_stems=4,
        dynamics_dim=int(dyn_all.shape[2]) if dyn_all is not None else 16,
        proj_dim=proj_dim,
        use_stems=has_stems,
    )

    # Fit standardisation strictly on training items (ds.keys already excludes held-out artists!)
    with torch.no_grad():
        model.om_mu.copy_(om_all.mean(dim=(0, 1), keepdim=True))
        model.om_sd.copy_(om_all.std(dim=(0, 1), keepdim=True) + 1e-6)
        model.mu_mu.copy_(mu_all.mean(dim=(0, 1), keepdim=True))
        model.mu_sd.copy_(mu_all.std(dim=(0, 1), keepdim=True) + 1e-6)
        if has_stems and st_all is not None and dyn_all is not None:
            # Sample up to 2048 rows to compute stem stats quickly without copying full fp32 tensor
            n_st = min(len(ds.keys), 2048)
            s_idx = rng.choice(len(ds.keys), size=n_st, replace=False)
            st_sub = st_all[s_idx].float()
            model.st_mu.copy_(st_sub.mean(dim=(0, 1), keepdim=True))
            model.st_sd.copy_(st_sub.std(dim=(0, 1), keepdim=True) + 1e-6)
            model.dyn_mu.copy_(dyn_all.mean(dim=(0, 1), keepdim=True))
            model.dyn_sd.copy_(dyn_all.std(dim=(0, 1), keepdim=True) + 1e-6)

    # Build positive adjacency weight dict for graded pairwise SigLIP + spectral SVD anchor
    pos_adj: dict[int, dict[int, float]] = defaultdict(dict)
    max_w = float(ds.weights.max()) + 1e-6
    norm_w = np.clip(ds.weights / max_w, 0.15, 1.0).astype(np.float32)
    for (a, b), nw in zip(ds.pairs, norm_w):
        ia, ib = int(a), int(b)
        pos_adj[ia][ib] = max(pos_adj[ia].get(ib, 0.0), float(nw))
        pos_adj[ib][ia] = max(pos_adj[ib].get(ia, 0.0), float(nw))

    # Spectral PureSVD / ELSA low-rank graph target strictly on training items (zero held-out artists!)
    svd_targets: torch.Tensor | None = None
    svd_valid: torch.Tensor | None = None
    try:
        n_nodes = len(ds.keys)
        k_svd = min(model.svd_dim, max(4, n_nodes - 2))
        if n_nodes >= 16 and len(ds.pairs) >= 16:
            rows_sp = np.concatenate([ds.pairs[:, 0], ds.pairs[:, 1]])
            cols_sp = np.concatenate([ds.pairs[:, 1], ds.pairs[:, 0]])
            vals_sp = np.concatenate([norm_w, norm_w])
            deg = np.bincount(rows_sp, weights=vals_sp, minlength=n_nodes).astype(np.float32)
            inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-6)), 0.0)
            norm_vals = vals_sp * inv_sqrt_d[rows_sp] * inv_sqrt_d[cols_sp]
            idx_sp = torch.tensor(np.stack([rows_sp, cols_sp]), dtype=torch.long)
            S_sp = torch.sparse_coo_tensor(idx_sp, torch.from_numpy(norm_vals), size=(n_nodes, n_nodes)).coalesce()
            # Audit #6 P0-1: symmetric zero-diagonal / cross-artist matrices are indefinite;
            # retain strictly positive eigenpairs ((U * V).sum(0) > 0.99 and rq > 0) so negative
            # eigenvalues are NEVER sign-flipped into positive attraction targets.
            q_over = min(n_nodes - 1, max(k_svd + 8, int(round(1.6 * k_svd))))
            U, sig, V = torch.svd_lowrank(S_sp, q=q_over, niter=4)
            align = (U * V).sum(dim=0)
            rq = sig * align
            pos_mask = (align > 0.99) & (rq > 1e-6)
            pos_idx = torch.nonzero(pos_mask, as_tuple=False).reshape(-1)
            if pos_idx.numel() > 0:
                order = torch.argsort(rq[pos_idx], descending=True)[:k_svd]
                keep = pos_idx[order]
                assert float(align[keep].min().item()) > 0.99, "non-positive symmetric eigenpair retained"
                u_emb = U[:, keep] * torch.sqrt(rq[keep]).unsqueeze(0)
            else:
                u_emb = torch.zeros((n_nodes, 0), dtype=U.dtype, device=U.device)
            if u_emb.shape[1] < model.svd_dim:
                u_emb = F.pad(u_emb, (0, model.svd_dim - u_emb.shape[1]))
            u_emb = F.normalize(u_emb, dim=-1)
            svd_targets = u_emb.to(device)
            svd_valid = torch.from_numpy((deg > 0) & (u_emb.norm(dim=-1).cpu().numpy() > 1e-6)).to(device)
    except Exception as e:  # noqa: BLE001
        log.debug("spectral SVD anchor skipped: %s", e)

    art_map = {a: i for i, a in enumerate(sorted(set(ds.artist_of)))}
    art_codes = np.array([art_map[a] for a in ds.artist_of], dtype=np.int64)

    # Pre-compute frozen acoustic vectors strictly on training items for geometry-preservation reg
    # Phase 6c Bug #1 & #2 fix: PCA-whiten MuQ-MuLan (primary) + down-weighted whitened OMAR-RQ
    with torch.no_grad():
        mu_pool = mu_all.mean(dim=1).cpu().numpy()
        om_pool = om_all.mean(dim=(1, 2)).cpu().numpy()
        if len(mu_pool) >= 32:
            mu_w, _ = fit_whiten_matrix(mu_pool, k=min(256, mu_pool.shape[1]), lam=1e-3, seed=seed)
            om_w, _ = fit_whiten_matrix(om_pool, k=min(256, om_pool.shape[1]), lam=0.05, drop_pc1=True, seed=seed)
            froz_np = np.concatenate([mu_w, 0.20 * om_w], axis=1)
            froz_np /= np.linalg.norm(froz_np, axis=1, keepdims=True) + 1e-8
            froz_all = torch.from_numpy(froz_np.astype(np.float32))
        else:
            om_m = om_all.mean(dim=(1, 2))
            om_m = F.normalize((om_m - om_m.mean(0, keepdim=True)) / (om_m.std(0, keepdim=True) + 1e-6), dim=-1)
            mu_bar = mu_all.mean(dim=1)
            mu_m = F.normalize(mu_bar - mu_bar.mean(0, keepdim=True), dim=-1)
            froz_all = F.normalize(torch.cat([mu_m, 0.20 * om_m], dim=-1), dim=-1)

    model = model.to(device)
    p_probs = ds.weights.astype(np.float64)
    p_probs = p_probs / (p_probs.sum() + 1e-12)
    B = min(batch_size, max(32, len(ds.pairs) // 4))
    steps_per_ep = max(8, min(70, len(ds.pairs) // B))
    total_steps = epochs * steps_per_ep

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.15)

    def _slice_batch(idx_np: np.ndarray):
        idx_t = torch.from_numpy(idx_np)
        o = om_all[idx_t].to(device)
        m = mu_all[idx_t].to(device)
        if has_stems and st_all is not None:
            s = st_all[idx_t].float().to(device)
            a = act_all[idx_t].to(device)
            d = dyn_all[idx_t].to(device)
            return o, m, s, a, d
        return o, m, None, None, None

    model.train()
    last_loss = 0.0
    for step in range(total_steps):
        sel = rng.choice(len(ds.pairs), size=B, replace=len(ds.pairs) < B, p=p_probs)
        ab = ds.pairs[sel]
        flip = rng.random(B) < 0.5
        a_idx = np.where(flip, ab[:, 1], ab[:, 0])
        b_idx = np.where(flip, ab[:, 0], ab[:, 1])

        oa, ma, sa, aa, da = _slice_batch(a_idx)
        ob, mb, sb, ab_act, db = _slice_batch(b_idx)

        # Phase 6c Bug #3 fix: add jitter strictly AFTER standardization inside model.forward()!
        za = model(oa, ma, sa, aa, da, noise_std=0.04)  # (B, D)
        zb = model(ob, mb, sb, ab_act, db, noise_std=0.04)

        scale = model.logit_scale.exp().clamp(1.0, 40.0)
        sim = za @ zb.T                 # (B, B)
        logits_sig = scale * sim + model.logit_bias

        # Graded pairwise SigLIP target matrix y_ij in [0, 1] (arXiv:2303.15343)
        a_art = art_codes[a_idx]
        b_art = art_codes[b_idx]
        same_art = (a_art[:, None] == b_art[None, :])
        same_item = (
            (a_idx[:, None] == b_idx[None, :])
            | (a_idx[:, None] == a_idx[None, :])
            | (b_idx[:, None] == b_idx[None, :])
        )
        y_mat = np.zeros((B, B), dtype=np.float32)
        for r_i in range(B):
            adj = pos_adj[int(a_idx[r_i])]
            for c_j in range(B):
                y_mat[r_i, c_j] = adj.get(int(b_idx[c_j]), 0.0)
        diag = np.eye(B, dtype=bool)
        # Ensure diagonal pairs carry their exact graded sample weight (0.15..1.0)
        y_mat[diag] = np.maximum(y_mat[diag], norm_w[sel])
        # Mask same-artist and same-anchor/target off-diagonal pairs (not true negatives)
        ignore = (same_art | same_item) & (~diag) & (y_mat <= 0.0)

        w_t = torch.from_numpy(y_mat).to(device)
        y_bin = (w_t > 0.0).float()
        valid_m = torch.from_numpy(~ignore).to(device)
        # LEG-01: keep binary labels y in {0, 1} so weak positives are NEVER pushed negative;
        # apply edge confidence `w_t` strictly as a multiplicative sample weight on positives.
        bce = F.binary_cross_entropy_with_logits(logits_sig, y_bin, reduction="none")
        pos_m = valid_m & (w_t > 0.0)
        neg_m = valid_m & (w_t <= 0.0)
        loss_pos = (
            (bce * w_t)[pos_m].sum() / w_t[pos_m].sum().clamp(min=1e-6)
            if pos_m.any()
            else torch.tensor(0.0, device=device)
        )
        loss_neg = bce[neg_m].mean() if neg_m.any() else torch.tensor(0.0, device=device)
        loss = loss_pos + loss_neg

        # Acoustic-geometry preservation regularizer on non-positive pairs so sparse/unseen artists
        # never lose pretrained OMAR-RQ + MuQ-MuLan neighborhood structure!
        if neg_m.any():
            fa = froz_all[torch.from_numpy(a_idx)].to(device)
            fb = froz_all[torch.from_numpy(b_idx)].to(device)
            sim_froz = fa @ fb.T
            loss = loss + 0.45 * F.mse_loss(sim[neg_m], sim_froz[neg_m])

        # Spectral PureSVD / ELSA cosine anchor (0.25 weight) to preserve macro-scene geometry
        if svd_targets is not None and svd_valid is not None:
            both_i = torch.from_numpy(np.concatenate([a_idx, b_idx])).to(device)
            both_z = torch.cat([za, zb], dim=0)
            vm = svd_valid[both_i]
            if vm.any():
                pred_u = F.normalize(model.svd_head(both_z[vm]), dim=-1)
                tgt_u = svd_targets[both_i[vm]]
                loss = loss + 0.25 * (1.0 - (pred_u * tgt_u).sum(dim=-1)).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    return model.cpu(), {
        "n_keys": len(ds.keys),
        "n_pairs": int(len(ds.pairs)),
        "pair_counts": ds.pair_counts,
        "use_stems": has_stems,
        "has_svd_anchor": svd_targets is not None,
        "final_loss": round(last_loss, 4),
    }


def build_acarec_artist_embeddings(
    db_path: str | Path,
    keys: list[str],
    cf_map: dict[str, np.ndarray],
    *,
    exclude_artists: set[str] | None = None,
    allowed_catalog_keys: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ACARec-style artist-catalog pooling (arXiv:2604.07090).

    For each item `k` in `keys`, pools:
      1. Its artist's OTHER catalog tracks' CF embeddings (strictly leave-one-track-out!).
      2. Its artist's ListenBrainz `similar-artists` / catalog neighbor artists' CF embeddings.
    Strictly masks to zero (mask=False) any artist in `exclude_artists` (e.g., unseen-artist holdout)
    so cold-start unseen-artist generalization has zero leakage.

    Returns (artist_cf_embs (N, D) float32, artist_cf_mask (N,) bool).
    """
    exclude = {norm_artist(a) for a in (exclude_artists or set()) if a}
    if not keys or not cf_map:
        return np.zeros((len(keys), 256), dtype=np.float32), np.zeros(len(keys), dtype=bool)
    dim = int(next(iter(cf_map.values())).shape[0])

    con = connect(db_path)
    key_artist: dict[str, str] = {}
    artist_keys: dict[str, list[str]] = defaultdict(list)
    for r in con.execute("SELECT id, artist, album_artist FROM tracks"):
        k = f"track:{r['id']}"
        pa = primary_artist(r["artist"] or r["album_artist"])
        if pa:
            key_artist[k] = pa
            if k in cf_map and pa not in exclude and (allowed_catalog_keys is None or k in allowed_catalog_keys):
                artist_keys[pa].append(k)
    for r in con.execute("SELECT id, artist FROM candidates"):
        k = f"candidate:{r['id']}"
        pa = primary_artist(r["artist"])
        if pa:
            key_artist[k] = pa
            if k in cf_map and pa not in exclude and (allowed_catalog_keys is None or k in allowed_catalog_keys):
                artist_keys[pa].append(k)

    # Artist-level mean CF vectors (strictly excluding `exclude_artists`)
    artist_mean: dict[str, np.ndarray] = {}
    for a, ks in artist_keys.items():
        if ks:
            m = np.stack([cf_map[k] for k in ks]).mean(axis=0).astype(np.float32)
            artist_mean[a] = m / (np.linalg.norm(m) + 1e-8)

    # Catalog-level neighbor artists (ListenBrainz similar-artists + graph_edges neighbors)
    nbrs: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in con.execute("SELECT ref_artist, sim_artist, score FROM lb_similar_artists"):
        ra, sa, sc = r["ref_artist"], r["sim_artist"], float(r["score"] or 0.0)
        if ra and sa and ra != sa and ra not in exclude and sa not in exclude and sa in artist_mean:
            nbrs[ra].append((sa, math.log1p(sc)))
    for r in con.execute("SELECT src_artist, target, weight FROM graph_edges WHERE edge_type='neighbor'"):
        ra, sa, w = r["src_artist"], r["target"], float(r["weight"] or 1.0)
        if ra and sa and ra != sa and ra not in exclude and sa not in exclude and sa in artist_mean:
            nbrs[ra].append((sa, w))
    con.close()

    out = np.zeros((len(keys), dim), dtype=np.float32)
    mask = np.zeros(len(keys), dtype=bool)
    for i, k in enumerate(keys):
        pa = key_artist.get(k, "")
        if not pa or pa in exclude:
            continue
        # 1. Leave-one-track-out sibling tracks by the same artist
        sibs = [sk for sk in artist_keys.get(pa, []) if sk != k]
        parts = []
        weights = []
        if sibs:
            v_sib = np.stack([cf_map[sk] for sk in sibs]).mean(axis=0).astype(np.float32)
            parts.append(v_sib / (np.linalg.norm(v_sib) + 1e-8))
            weights.append(1.0)
        # 2. Neighbor artists in ListenBrainz / catalog graph
        nb_list = nbrs.get(pa, [])
        if nb_list:
            nb_v = np.zeros(dim, dtype=np.float32)
            w_sum = 0.0
            for na_b, w in nb_list[:20]:
                nb_v += w * artist_mean[na_b]
                w_sum += w
            if w_sum > 0:
                nb_v /= (np.linalg.norm(nb_v) + 1e-8)
                parts.append(nb_v)
                weights.append(0.6)
        if parts:
            comb = sum(w * v for w, v in zip(weights, parts))
            out[i] = comb / (np.linalg.norm(comb) + 1e-8)
            mask[i] = True
    return out, mask


@torch.no_grad()
def project_store(
    model: GlobalTasteProjector,
    store: EmbeddingStore,
    keys: list[str],
    *,
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """Project `keys` purely from audio+stems+dynamics into global CF taste space (N, proj_dim)."""
    if not keys:
        return np.zeros((0, model.proj_dim), dtype=np.float32)
    model = model.to(device).eval()
    use_stems = bool(model.use_stems and store.has_v2)
    rows = store.rows(keys)
    outs = []
    for i in range(0, len(keys), batch_size):
        sub_k = keys[i : i + batch_size]
        sub_r = rows[i : i + batch_size]
        o = torch.from_numpy(store.omar[sub_r].astype(np.float32)).to(device)
        m = torch.from_numpy(store.mulan[sub_r].astype(np.float32)).to(device)
        if use_stems:
            v2 = store.get_v2_arrays(sub_k, fields=("omar_stems", "stem_active", "dynamics"))
            s = torch.from_numpy(v2["omar_stems"].astype(np.float32)).to(device)
            a = torch.from_numpy(v2["stem_active"].astype(bool)).to(device)
            d = torch.from_numpy(v2["dynamics"].astype(np.float32)).to(device)
            z = model(o, m, s, a, d)
        else:
            z = model(o, m)
        outs.append(z.cpu().numpy())
    model.cpu()
    return np.concatenate(outs, axis=0).astype(np.float32)


def save_projector(model: GlobalTasteProjector, path: str | Path, meta: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "kw": {
                "omar_dim": model.omar_dim,
                "n_groups": model.n_groups,
                "mulan_dim": model.mulan_dim,
                "n_stems": model.n_stems,
                "dynamics_dim": model.dynamics_dim,
                "proj_dim": model.proj_dim,
                "use_stems": model.use_stems,
            },
            "meta": meta,
        },
        p,
    )


def load_projector(path: str | Path) -> tuple[GlobalTasteProjector, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GlobalTasteProjector(**ck["kw"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck.get("meta", {})
