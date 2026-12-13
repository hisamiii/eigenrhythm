"""Phase 8 Wave 2A Local Fast Falsification Architectures (`A09..A14`, `A18`, `A30`, `A36`, `A49`, `A50`).

Implements clean, leak-free, CPU-inference-compatible (and optional ROCm/CUDA GPU training)
modules for every Wave-2A local falsification bake-off:
  - `A49` (`ReliabilityGaussianPoEGater`): Learned soft re-normalized per-user/per-item
    multi-view Gaussian Product-of-Experts gating (zero hard thresholds / hard zeroing)
    with built-in Broken-Q permutation audit (`2606.26473`).
  - `A30` (`PolyNSDSheafDiffusion`): 100% zero-CF 4-view mutual-kNN + DBSN-normalized
    cellular sheaf diffusion with Chebyshev polynomial recurrence (`2512.00242`, `2605.19021`).
  - `A13` (`SimFSQEngram*` vs `UltraMemV2ResMem*`): Right-sized (`512..2048` slots, `<3ms` CPU)
    memory-table predictors for BOTH CF residual (`z_cf - z_lin`) and Stage-2 taste reranking.
  - `A11` (`STRMStage2Ranker`): Weight-tied looped/recursive Stage-2 set ranker (`T=2..4` steps,
    step embeddings, EMA-damped single state, sparse same-artist pooling; `2611.23677`).
  - `A09` (`Taste2LoRAStage2Ranker`): Coordinate-invariant multi-slot (`S=2`) history-to-LoRA
    hypernetwork generating zero-init rank-4 per-user residual adapters (`2602.15902`).
  - `A10` (`MiniTastePFNRanker` & `MiniWHALERanker`): Coordinate-free pairwise history-candidate
    cross-attention ranker (`O(K*L_h)`) and `Wukong+HSTU` factorized interaction ranker.
  - `A14` (`MeanFlowDiffCold` & `DiffColdUserTransport`): 1-step MeanFlow / JiT clean-x
    conditional cold-start multi-hypothesis generator (`M=4` orthogonal latent seeds).
  - `A50` (`DealRank16x32Ranker`, `anchor_qe_prf_score`) + `MoiraiQuantileGloP` (`2511.11698`)
    + `condorcet_nash_select` (`A36`, `2503.10990`).
  - `A18` (`solve_kra_temporal_ridge`, `GemiRecDictionary`): Kernel Ridge Attention recursive
    selective-forgetting decay (`2611.23896`) targeting `FM-6` temporal taste drift.
"""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.phase8_wave1 import (
    WAVE1_CF_FEATURE_INDICES,
    AnchorBankDBSN,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 0. Data Directory Resolution & Device Helpers
# ---------------------------------------------------------------------------


def resolve_data_dir(explicit: Path | str | None = None) -> Path:
    """Resolve the repository `data/` directory cleanly from either main repo or a git worktree."""
    if explicit is not None:
        p = Path(explicit)
        if p.exists():
            return p
    local = Path("data")
    if (local / "bench_p6").exists() or (local / "phase8_wave1").exists():
        return local.resolve()
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        cand = Path(common).resolve().parent / "data"
        if cand.exists():
            return cand
    except Exception:  # noqa: BLE001
        pass
    return local.resolve()


def pick_torch_device(prefer_gpu: bool = True) -> torch.device:
    """Select GPU (ROCm/CUDA) when available and requested, else CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. Fast GPU/CPU Cap-Feasible LambdaRank + Generic Stage-2 Trainer
# ---------------------------------------------------------------------------


def fast_cap_feasible_lambdarank_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    cand_arts: torch.Tensor | None = None,
    *,
    valid_mask: torch.Tensor | None = None,
    ips_weights: torch.Tensor | None = None,
    cap: int = 2,
    listnet_weight: float = 0.45,
    lambdarank_weight: float = 0.55,
    temp: float = 1.0,
) -> torch.Tensor:
    """Vectorized GPU-friendly within-user ListNet + Cap-Feasible `cap=2` LambdaRank + `Mult-IPS`.

    Exact mathematical match to Wave 1 `cap_feasible_lambdarank_loss`, accelerated via batched
    GPU pairwise ops on top-`P` positive items per user (5-15x faster on ROCm/CUDA).
    """
    B, K = logits.shape
    device = logits.device
    if valid_mask is not None:
        logits_m = logits.masked_fill(~valid_mask, -1e4)
        y_m = y.masked_fill(~valid_mask, 0.0)
    else:
        logits_m = logits
        y_m = y

    y_eff = y_m * ips_weights if ips_weights is not None else y_m
    has_pos = y_eff.sum(dim=1) > 0.0
    if not has_pos.any():
        return logits.sum() * 0.0

    # 1. Graded ListNet (within-user distribution matching ONLY)
    y_hp = y_eff[has_pos]
    l_hp = logits_m[has_pos]
    p_tgt = y_hp / y_hp.sum(dim=1, keepdim=True).clamp(min=1e-6)
    loss_listnet = -(p_tgt * F.log_softmax(l_hp / float(temp), dim=-1)).sum(dim=-1).mean()

    if lambdarank_weight <= 0.0:
        return float(listnet_weight) * loss_listnet

    # 2. Compute cap-feasible discounts & IDCG on CPU numpy (fast O(B*K) integer pass)
    logits_np = logits_m.detach().cpu().numpy()
    y_np = y_eff.detach().cpu().numpy()
    arts_np = cand_arts.detach().cpu().numpy() if cand_arts is not None else None
    vm_np = valid_mask.detach().cpu().numpy() if valid_mask is not None else None

    eff_disc_np = np.zeros((B, K), dtype=np.float32)
    idcg_np = np.ones(B, dtype=np.float32)
    valid_b_list: list[int] = []
    inv_log2 = (1.0 / np.log2(np.arange(K, dtype=np.float64) + 2.0)).astype(np.float32)

    for b in range(B):
        yb_np = y_np[b]
        if not np.any(yb_np > 0.0):
            continue
        valid_b_list.append(b)
        order = np.argsort(-logits_np[b], kind="mergesort")
        if cap > 0 and arts_np is not None:
            cnts: dict[int, int] = {}
            slate_pos = 0
            for p in order:
                if vm_np is not None and not vm_np[b, p]:
                    continue
                a = int(arts_np[b, p])
                c = cnts.get(a, 0)
                if c < cap:
                    eff_disc_np[b, p] = inv_log2[slate_pos]
                    cnts[a] = c + 1
                    slate_pos += 1
            ideal_ord = np.argsort(-yb_np, kind="mergesort")
            idcg_val = 0.0
            i_cnts: dict[int, int] = {}
            i_pos = 0
            for p in ideal_ord:
                if yb_np[p] <= 0.0:
                    break
                a = int(arts_np[b, p])
                c = i_cnts.get(a, 0)
                if c < cap:
                    idcg_val += float(yb_np[p]) * float(inv_log2[i_pos])
                    i_cnts[a] = c + 1
                    i_pos += 1
                    if i_pos >= 20:
                        break
            idcg_np[b] = max(idcg_val, 1e-6)
        else:
            eff_disc_np[b, order] = inv_log2[:K]
            y_s = np.sort(yb_np)[::-1][:20]
            idcg_np[b] = max(float(np.sum(y_s * inv_log2[: len(y_s)])), 1e-6)

    if not valid_b_list:
        return float(listnet_weight) * loss_listnet

    disc_t = torch.from_numpy(eff_disc_np).to(device)
    idcg_t = torch.from_numpy(idcg_np).to(device)

    # Vectorized pairwise LambdaRank on positive rows (capped at max_pos in batch)
    vb = torch.tensor(valid_b_list, dtype=torch.long, device=device)
    y_v = y_eff[vb]  # (Bv, K)
    l_v = logits_m[vb]  # (Bv, K)
    d_v = disc_t[vb]  # (Bv, K)
    idcg_v = idcg_t[vb].unsqueeze(1).unsqueeze(2)  # (Bv, 1, 1)
    vm_v = valid_mask[vb] if valid_mask is not None else None

    pos_counts = (y_v > 0.0).sum(dim=1)
    max_p = int(pos_counts.max().item())
    # Gather top `max_p` positive positions per user via topk on y_v
    y_pos, pos_idx = torch.topk(y_v, k=max_p, dim=1, largest=True, sorted=False)  # (Bv, P)
    l_pos = torch.gather(l_v, 1, pos_idx)  # (Bv, P)
    d_pos = torch.gather(d_v, 1, pos_idx)  # (Bv, P)

    pair_m = (y_pos.unsqueeze(2) > y_v.unsqueeze(1)) & (y_pos.unsqueeze(2) > 0.0)  # (Bv, P, K)
    if vm_v is not None:
        pair_m = pair_m & vm_v.unsqueeze(1)

    diff = l_pos.unsqueeze(2) - l_v.unsqueeze(1)  # (Bv, P, K)
    delta_g = (y_pos.unsqueeze(2) - y_v.unsqueeze(1)).abs()
    delta_d = (d_pos.unsqueeze(2) - d_v.unsqueeze(1)).abs()
    w_pair = (delta_g * delta_d / idcg_v).clamp(min=1e-5) + 0.02 * (delta_g / idcg_v)
    w_pair = w_pair * pair_m.float()

    pair_loss = F.softplus(-diff) * w_pair
    per_u_num = pair_loss.sum(dim=(1, 2))
    per_u_den = w_pair.sum(dim=(1, 2)).clamp(min=1e-6)
    has_pairs = w_pair.sum(dim=(1, 2)) > 0.0
    loss_lr = (per_u_num[has_pairs] / per_u_den[has_pairs]).mean() if has_pairs.any() else logits.sum() * 0.0

    return float(listnet_weight) * loss_listnet + float(lambdarank_weight) * loss_lr


def _eval_val_ndcg20_fast(
    preds: np.ndarray,
    y_val: np.ndarray,
    cand_arts: np.ndarray | None = None,
    *,
    max_per_artist: int | None = None,
) -> float:
    """Fast validation NDCG@20 over Stage-2 `(U, K)` candidate matrices."""
    U, K = preds.shape
    inv_log2 = 1.0 / np.log2(np.arange(20, dtype=np.float64) + 2.0)
    nds: list[float] = []
    for u in range(U):
        yu = y_val[u]
        if not np.any(yu > 0.0):
            continue
        order = np.argsort(-preds[u], kind="mergesort")
        if max_per_artist is not None and max_per_artist > 0 and cand_arts is not None:
            au = cand_arts[u]
            cnts: dict[int, int] = {}
            sel: list[int] = []
            for p in order:
                a = int(au[p])
                if a < 0:
                    continue
                c = cnts.get(a, 0)
                if c < max_per_artist:
                    sel.append(int(p))
                    cnts[a] = c + 1
                    if len(sel) >= 20:
                        break
            top20 = np.asarray(sel, dtype=np.int64)
            # Cap-feasible IDCG on graded y
            i_ord = np.argsort(-yu, kind="mergesort")
            i_cnts: dict[int, int] = {}
            idcg = 0.0
            ipos = 0
            for p in i_ord:
                if yu[p] <= 0.0:
                    break
                a = int(au[p])
                c = i_cnts.get(a, 0)
                if c < max_per_artist:
                    idcg += float(yu[p]) * float(inv_log2[ipos])
                    i_cnts[a] = c + 1
                    ipos += 1
                    if ipos >= 20:
                        break
        else:
            top20 = order[:20]
            y_s = np.sort(yu)[::-1][:20]
            idcg = float(np.sum(y_s * inv_log2[: len(y_s)]))
        if idcg <= 1e-8 or len(top20) == 0:
            continue
        dcg = float(np.sum(yu[top20] * inv_log2[: len(top20)]))
        nds.append(dcg / idcg)
    return float(np.mean(nds)) if nds else 0.0


def train_stage2_ranker(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cand_arts_tr: np.ndarray | None = None,
    *,
    pure_aud_tr: np.ndarray | None = None,
    ips_weights_tr: np.ndarray | None = None,
    extra_tr: dict[str, np.ndarray] | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cand_arts_val: np.ndarray | None = None,
    extra_val: dict[str, np.ndarray] | None = None,
    cf_dropout_prob: float = 0.35,
    cf_feature_indices: tuple[int, ...] = WAVE1_CF_FEATURE_INDICES,
    cap: int = 2,
    mult_ips_target: float = 0.35,
    audio_corr_penalty: float = 0.0,
    audio_corr_floor: float = 0.05,
    aux_loss_fn: Any = None,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 0.04,
    patience: int = 4,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict]:
    """Unified GPU/CPU Stage-2 trainer supporting arbitrary ranker architectures & auxiliary losses."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    has_pos = y_tr.sum(axis=1) > 0.0
    X_np = np.asarray(X_tr[has_pos], dtype=np.float32)
    Y_np = np.asarray(y_tr[has_pos], dtype=np.float32)
    A_np = np.asarray(cand_arts_tr[has_pos], dtype=np.int64) if cand_arts_tr is not None else None
    PA_np = np.asarray(pure_aud_tr[has_pos], dtype=np.float32) if pure_aud_tr is not None else None
    IPS_np = np.asarray(ips_weights_tr[has_pos], dtype=np.float32) if ips_weights_tr is not None else None
    ex_tr = {k: np.asarray(v[has_pos]) for k, v in (extra_tr or {}).items()}

    U_ok, K, F_dim = X_np.shape
    model = model.to(dev)
    if U_ok == 0:
        model.eval()
        return model.cpu(), {"n_train_users": 0, "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}

    valid_cf_idx = [i for i in cf_feature_indices if 0 <= i < F_dim]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, (U_ok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)

    best_obj = -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(U_ok)
        ips_alpha = float(mult_ips_target) * (float(ep - 1) / max(float(epochs - 1), 1.0))

        for i0 in range(0, U_ok, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = torch.from_numpy(X_np[idx].copy()).to(dev)
            yb = torch.from_numpy(Y_np[idx]).to(dev)
            ab = torch.from_numpy(A_np[idx]).to(dev) if A_np is not None else None
            vm = (ab >= 0) if ab is not None else None
            pab = torch.from_numpy(PA_np[idx]).to(dev) if PA_np is not None else None
            ex_b = {k: torch.from_numpy(v[idx]).to(dev) for k, v in ex_tr.items()}

            if cf_dropout_prob > 0.0 and valid_cf_idx:
                drop_u = torch.rand(xb.shape[0], device=dev) < float(cf_dropout_prob)
                if drop_u.any():
                    for ci in valid_cf_idx:
                        xb[drop_u, :, ci] = 0.0
                    if pab is not None:
                        pa_d = pab[drop_u]
                        xb[drop_u, :, 0] = pa_d
                        xb[drop_u, :, 1] = pa_d
                        if F_dim > 2:
                            xb[drop_u, :, 2] = pa_d - pa_d.max(dim=1, keepdim=True).values
                        if F_dim > 26:
                            xb[drop_u, :, 26] = pa_d
                    if "pair_sims" in ex_b:
                        ps_d = ex_b["pair_sims"].clone()
                        ps_d[drop_u, ..., 0] = 0.0
                        ex_b["pair_sims"] = ps_d

            out = model(xb, cand_arts=ab, **ex_b) if _accepts_kwargs(model) else model(xb)
            aux_loss = None
            if isinstance(out, tuple):
                logits, aux_loss = out[0], out[1]
            else:
                logits = out

            ips_b = None
            if IPS_np is not None and ips_alpha > 0.0:
                ips_b = (1.0 - ips_alpha) + ips_alpha * torch.from_numpy(IPS_np[idx]).to(dev)

            loss = fast_cap_feasible_lambdarank_loss(
                logits, yb, ab, valid_mask=vm, ips_weights=ips_b, cap=cap,
            )
            if aux_loss is not None:
                loss = loss + aux_loss
            if aux_loss_fn is not None:
                loss = loss + aux_loss_fn(model, xb, yb, logits, vm)

            if audio_corr_penalty > 0.0 and pab is not None:
                l_z = (logits - logits.mean(dim=1, keepdim=True)) / (logits.std(dim=1, keepdim=True) + 1e-5)
                delta = l_z - xb[:, :, 0]
                d_c = delta - delta.mean(dim=1, keepdim=True)
                a_c = pab - pab.mean(dim=1, keepdim=True)
                corr_b = (d_c * a_c).sum(dim=1) / (torch.sqrt((d_c * d_c).sum(dim=1) * (a_c * a_c).sum(dim=1)) + 1e-5)
                loss = loss + float(audio_corr_penalty) * F.relu(float(audio_corr_floor) - corr_b).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        if X_val is not None and y_val is not None and len(X_val) > 0:
            preds = predict_stage2_ranker(model, X_val, cand_arts=cand_arts_val, extra=extra_val, device=dev)
            v_unc = _eval_val_ndcg20_fast(preds, y_val)
            v_c2 = _eval_val_ndcg20_fast(preds, y_val, cand_arts_val, max_per_artist=cap) if cand_arts_val is not None else v_unc
            obj = 0.5 * v_unc + 0.5 * v_c2
            if obj > best_obj + 1e-5:
                best_obj = obj
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()
    return model, {
        "n_train_users": int(U_ok),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "best_epoch": int(best_ep or epochs),
        "best_val_obj": round(float(best_obj), 5) if best_obj >= 0.0 else None,
        "device_used": str(dev),
    }


def _accepts_kwargs(model: nn.Module) -> bool:
    return bool(getattr(model, "accepts_extra_kwargs", False))


@torch.no_grad()
def predict_stage2_ranker(
    model: nn.Module,
    X: np.ndarray,
    *,
    cand_arts: np.ndarray | None = None,
    extra: dict[str, np.ndarray] | None = None,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Run Stage-2 inference on CPU or GPU; returns `(U, K)` float32 logits."""
    dev = torch.device(device)
    was_dev = next(model.parameters()).device
    if was_dev != dev:
        model = model.to(dev)
    model.eval()
    U, K, _ = X.shape
    out = np.zeros((U, K), dtype=np.float32)
    ex = extra or {}
    use_kw = _accepts_kwargs(model)
    for i0 in range(0, U, batch_size):
        i1 = min(U, i0 + batch_size)
        xb = torch.from_numpy(np.asarray(X[i0:i1], dtype=np.float32)).to(dev)
        if use_kw:
            ab = torch.from_numpy(np.asarray(cand_arts[i0:i1], dtype=np.int64)).to(dev) if cand_arts is not None else None
            ex_b = {k: torch.from_numpy(np.asarray(v[i0:i1])).to(dev) for k, v in ex.items()}
            res = model(xb, cand_arts=ab, **ex_b)
        else:
            res = model(xb)
        logits = res[0] if isinstance(res, tuple) else res
        out[i0:i1] = logits.detach().cpu().numpy().astype(np.float32)
    if was_dev != dev:
        model.to(was_dev)
    return out


# ---------------------------------------------------------------------------
# 2. A49: Learned Soft Re-Normalized Multi-View Gating (Reliability Gaussian PoE)
# ---------------------------------------------------------------------------


class ReliabilityGaussianPoEGater(nn.Module):
    """Input-dependent soft re-normalized Gaussian Product-of-Experts multi-view gater (`A49`).

    Computes per-user, per-item log-precision weights `log_p_v(u, i)` across `V` Stage-1 views
    and smoothly re-normalizes via `softmax_v(log_p_v)` (ZERO hand-tuned hard thresholds or
    hard zeroing!). Includes `Broken-Q` reliability permutation audit (`2606.26473`).
    """

    def __init__(
        self,
        n_views: int,
        u_ctx_dim: int,
        i_ctx_dim: int,
        *,
        hidden_dim: int = 24,
        init_log_weights: np.ndarray | None = None,
    ):
        super().__init__()
        self.n_views = int(n_views)
        self.u_ctx_dim = int(u_ctx_dim)
        self.i_ctx_dim = int(i_ctx_dim)

        # Global view log-precision bias (smooth softmax baseline)
        if init_log_weights is not None:
            b0 = torch.tensor(np.asarray(init_log_weights, dtype=np.float32))
        else:
            b0 = torch.zeros(n_views, dtype=torch.float32)
        self.view_bias = nn.Parameter(b0)

        # User-reliability branch: maps user stats (log_len, entropy, top_share, atyp, audio_coh) -> view precision delta
        self.u_net = nn.Sequential(
            nn.Linear(u_ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_views),
        )
        # Item-reliability branch: maps item stats (atyp_c2, atyp_mu, hubness, view_coh) -> view precision delta
        self.i_net = nn.Sequential(
            nn.Linear(i_ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_views),
        )
        # Cross-interaction low-rank user-item reliability modulation
        self.u_proj = nn.Linear(u_ctx_dim, 8)
        self.i_proj = nn.Linear(i_ctx_dim, 8)
        self.inter_out = nn.Linear(8, n_views)
        # Score-agreement reliability signal: per-(u, i) deviation of each view from cross-view median/mean
        self.agree_scale = nn.Parameter(torch.zeros(n_views))
        # Temperature for softmax re-normalization
        self.log_temp = nn.Parameter(torch.tensor(0.0))

        # Near-zero init on dynamic branches so training starts at clean linear baseline
        nn.init.normal_(self.u_net[-1].weight, std=0.02)
        nn.init.zeros_(self.u_net[-1].bias)
        nn.init.normal_(self.i_net[-1].weight, std=0.02)
        nn.init.zeros_(self.i_net[-1].bias)
        nn.init.normal_(self.inter_out.weight, std=0.02)
        nn.init.zeros_(self.inter_out.bias)

    def compute_weights(
        self,
        view_scores: torch.Tensor,
        u_ctx: torch.Tensor,
        i_ctx: torch.Tensor,
        *,
        disagree_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return smoothly re-normalized soft view weights `(B, M, V)` summing to 1."""
        # view_scores: (B, M, V), u_ctx: (B, Du), i_ctx: (M, Di) or (B, M, Di)
        B, M, V = view_scores.shape
        u_delta = self.u_net(u_ctx).unsqueeze(1)  # (B, 1, V)
        if i_ctx.ndim == 2:
            i_delta = self.i_net(i_ctx).unsqueeze(0)  # (1, M, V)
            inter = self.inter_out(torch.tanh(self.u_proj(u_ctx).unsqueeze(1) * self.i_proj(i_ctx).unsqueeze(0)))
        else:
            i_delta = self.i_net(i_ctx)  # (B, M, V)
            inter = self.inter_out(torch.tanh(self.u_proj(u_ctx).unsqueeze(1) * self.i_proj(i_ctx)))

        # Cross-view disagreement signal (uncertainty of view v relative to ensemble mean)
        if disagree_override is not None:
            disagree = disagree_override
        else:
            v_mean = view_scores.mean(dim=-1, keepdim=True)
            disagree = (view_scores - v_mean).abs()  # (B, M, V)
        log_prec = (
            self.view_bias.view(1, 1, V)
            + u_delta
            + i_delta
            + inter
            + self.agree_scale.view(1, 1, V) * disagree
        )
        temp = torch.exp(self.log_temp.clamp(-1.0, 1.0))
        return F.softmax(log_prec / temp, dim=-1)

    def forward(
        self,
        view_scores: torch.Tensor,
        u_ctx: torch.Tensor,
        i_ctx: torch.Tensor,
        *,
        disagree_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.compute_weights(view_scores, u_ctx, i_ctx, disagree_override=disagree_override)
        fused = (w * view_scores).sum(dim=-1)
        return fused, w

    @torch.no_grad()
    def score_full_catalog(
        self,
        view_list: list[np.ndarray],
        u_ctx: np.ndarray,
        i_ctx: np.ndarray,
        *,
        shuffle_reliability: bool = False,
        seed: int = 42,
        batch_size: int = 128,
        device: torch.device | str = "cpu",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Score `(U, N)` full catalog with complete Broken-Q reliability shuffling (`2606.26473`)."""
        dev = torch.device(device)
        was_dev = next(self.parameters()).device
        if was_dev != dev:
            self.to(dev)
        self.eval()

        U, N = view_list[0].shape
        V = len(view_list)
        # Z-score each view per user cleanly
        z_views = np.stack([
            (v - v.mean(axis=1, keepdims=True)) / (v.std(axis=1, keepdims=True) + 1e-6)
            for v in view_list
        ], axis=-1).astype(np.float32)  # (U, N, V)

        uc = np.asarray(u_ctx, dtype=np.float32)
        ic = np.asarray(i_ctx, dtype=np.float32)
        perm_n_t = None
        if shuffle_reliability:
            rng = np.random.default_rng(seed)
            uc = uc[rng.permutation(U)]
            perm_n = rng.permutation(N)
            ic = ic[perm_n]
            perm_n_t = torch.from_numpy(perm_n).to(dev)

        ic_t = torch.from_numpy(ic).to(dev)
        out = np.zeros((U, N), dtype=np.float32)
        w_sum = np.zeros(V, dtype=np.float64)
        w_sq = np.zeros(V, dtype=np.float64)
        n_tot = 0

        for i0 in range(0, U, batch_size):
            i1 = min(U, i0 + batch_size)
            vs_b = torch.from_numpy(z_views[i0:i1]).to(dev)
            uc_b = torch.from_numpy(uc[i0:i1]).to(dev)
            dis_ov = None
            if perm_n_t is not None:
                # Shuffle cross-view disagreement signal across items too (complete Broken-Q audit!)
                dis_raw = (vs_b - vs_b.mean(dim=-1, keepdim=True)).abs()
                dis_ov = dis_raw[:, perm_n_t, :]
            fused_b, w_b = self.forward(vs_b, uc_b, ic_t, disagree_override=dis_ov)
            out[i0:i1] = fused_b.detach().cpu().numpy()
            w_np = w_b.detach().cpu().numpy().reshape(-1, V).astype(np.float64)
            w_sum += w_np.sum(axis=0)
            w_sq += (w_np * w_np).sum(axis=0)
            n_tot += len(w_np)

        if was_dev != dev:
            self.to(was_dev)

        w_mean = w_sum / max(n_tot, 1)
        w_std = np.sqrt(np.maximum(w_sq / max(n_tot, 1) - w_mean * w_mean, 0.0))
        return out, {
            "mean_weights": [round(float(x), 4) for x in w_mean],
            "std_weights": [round(float(x), 4) for x in w_std],
        }


def fit_reliability_poe_gater(
    val_views: list[np.ndarray],
    val_u_ctx: np.ndarray,
    i_ctx: np.ndarray,
    val_targets: list[set[int]],
    val_pools: list[np.ndarray],
    *,
    init_weights: np.ndarray | None = None,
    k_sample: int = 400,
    hidden_dim: int = 24,
    epochs: int = 25,
    lr: float = 3e-3,
    weight_decay: float = 0.05,
    entropy_reg: float = 0.02,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> tuple[ReliabilityGaussianPoEGater, dict]:
    """Fit `ReliabilityGaussianPoEGater` strictly on disjoint internal validation users."""
    dev = pick_torch_device(True) if device is None else torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    U, N = val_views[0].shape
    V = len(val_views)
    z_views = np.stack([
        (v - v.mean(axis=1, keepdims=True)) / (v.std(axis=1, keepdims=True) + 1e-6)
        for v in val_views
    ], axis=-1).astype(np.float32)  # (U, N, V)

    # Sample top-k_sample candidates + all positives per val user for fast ranking fit
    avg_sc = z_views.mean(axis=-1)
    cands_mat = np.zeros((U, k_sample), dtype=np.int64)
    y_mat = np.zeros((U, k_sample), dtype=np.float32)
    vs_mat = np.zeros((U, k_sample, V), dtype=np.float32)
    ic_mat = np.zeros((U, k_sample, i_ctx.shape[1]), dtype=np.float32)
    valid_u: list[int] = []

    for u in range(U):
        pool = val_pools[u]
        tgts = val_targets[u]
        if len(pool) < 10 or not tgts:
            continue
        p_sc = avg_sc[u, pool]
        k_eff = min(k_sample, len(pool))
        top_pos = np.argpartition(-p_sc, k_eff - 1)[:k_eff]
        c_u = pool[top_pos]
        # Ensure positives in pool are included
        pos_in_pool = [t for t in tgts if t in set(pool.tolist())]
        if not pos_in_pool:
            continue
        c_set = set(c_u.tolist())
        missing = [t for t in pos_in_pool if t not in c_set]
        if missing:
            c_u = c_u.copy()
            n_rep = min(len(missing), k_eff // 4)
            c_u[-n_rep:] = missing[:n_rep]
        cands_mat[u, :k_eff] = c_u
        vs_mat[u, :k_eff] = z_views[u, c_u]
        ic_mat[u, :k_eff] = i_ctx[c_u]
        for ki, tid in enumerate(c_u):
            if int(tid) in tgts:
                y_mat[u, ki] = 1.0
        if y_mat[u].sum() > 0:
            valid_u.append(u)

    # 80/20 internal split of val users so gater itself has zero overfit on val!
    perm_u = rng.permutation(valid_u)
    n_tr = max(1, int(0.8 * len(perm_u)))
    tr_idx = perm_u[:n_tr]
    ho_idx = perm_u[n_tr:] if len(perm_u) > n_tr else perm_u[:n_tr]

    init_lw = None
    if init_weights is not None:
        iw = np.maximum(np.asarray(init_weights, dtype=np.float64), 1e-3)
        iw /= iw.sum()
        init_lw = np.log(iw).astype(np.float32)

    gater = ReliabilityGaussianPoEGater(
        V, val_u_ctx.shape[1], i_ctx.shape[1], hidden_dim=hidden_dim, init_log_weights=init_lw,
    ).to(dev)
    opt = torch.optim.AdamW(gater.parameters(), lr=lr, weight_decay=weight_decay)

    vs_tr = torch.from_numpy(vs_mat[tr_idx]).to(dev)
    uc_tr = torch.from_numpy(np.asarray(val_u_ctx[tr_idx], dtype=np.float32)).to(dev)
    ic_tr = torch.from_numpy(ic_mat[tr_idx]).to(dev)
    y_tr_t = torch.from_numpy(y_mat[tr_idx]).to(dev)

    vs_ho = torch.from_numpy(vs_mat[ho_idx]).to(dev)
    uc_ho = torch.from_numpy(np.asarray(val_u_ctx[ho_idx], dtype=np.float32)).to(dev)
    ic_ho = torch.from_numpy(ic_mat[ho_idx]).to(dev)
    y_ho_np = y_mat[ho_idx]

    best_ho = -1.0
    best_st = {k: v.detach().cpu().clone() for k, v in gater.state_dict().items()}

    for ep in range(1, epochs + 1):
        gater.train()
        p_b = rng.permutation(len(tr_idx))
        for i0 in range(0, len(tr_idx), 64):
            sl = p_b[i0 : i0 + 64]
            fused, w = gater(vs_tr[sl], uc_tr[sl], ic_tr[sl])
            yb = y_tr_t[sl]
            p_tgt = yb / yb.sum(dim=1, keepdim=True).clamp(min=1e-6)
            loss_ln = -(p_tgt * F.log_softmax(fused * 2.0, dim=-1)).sum(dim=-1).mean()
            # Mild entropy regularizer prevents degenerate single-view collapse
            ent = -(w * torch.log(w.clamp(min=1e-6))).sum(dim=-1).mean()
            loss = loss_ln - float(entropy_reg) * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gater.parameters(), 1.0)
            opt.step()

        gater.eval()
        with torch.no_grad():
            f_ho, _ = gater(vs_ho, uc_ho, ic_ho)
            nd_ho = _eval_val_ndcg20_fast(f_ho.cpu().numpy(), y_ho_np)
        if nd_ho > best_ho + 1e-5:
            best_ho = nd_ho
            best_st = {k: v.detach().cpu().clone() for k, v in gater.state_dict().items()}

    gater.load_state_dict(best_st)
    gater = gater.cpu()
    gater.eval()
    return gater, {
        "n_val_train": int(len(tr_idx)),
        "n_val_holdout": int(len(ho_idx)),
        "best_holdout_ndcg20": round(float(best_ho), 5),
        "n_params": int(sum(p.numel() for p in gater.parameters() if p.requires_grad)),
    }


# ---------------------------------------------------------------------------
# 3. A30: PolyNSD / DNSD 4-View Audio Cellular Sheaf Diffusion
# ---------------------------------------------------------------------------


class PolyNSDSheafDiffusion:
    """100% zero-CF multi-view mutual-kNN + DBSN cellular sheaf diffusion (`2512.00242`, `2605.19021`).

    Constructs symmetric sparse mutual-kNN normalized adjacency matrices per audio view
    (with DBSN hubness suppression so mega-hubs never flood obscure subgraphs) and applies
    degree-`K` Chebyshev polynomial sheaf diffusion (`PolyNSD`) with view-disagreement signed
    attenuation (`DNSD`). Strictly `<3 ms` CPU sparse SpMV per query!
    """

    def __init__(
        self,
        view_adjs: list[sp.csr_matrix],
        view_weights: np.ndarray,
        cheb_coeffs: np.ndarray,
        dnsd_conflict_gamma: float = 0.0,
    ):
        self.view_adjs = view_adjs
        self.view_weights = np.asarray(view_weights, dtype=np.float32)
        self.cheb_coeffs = np.asarray(cheb_coeffs, dtype=np.float32)
        self.dnsd_conflict_gamma = float(dnsd_conflict_gamma)
        self.P_combined = self._build_combined_operator()

    def _build_combined_operator(self) -> sp.csr_matrix:
        w = self.view_weights / max(float(np.sum(np.abs(self.view_weights))), 1e-6)
        N = self.view_adjs[0].shape[0]
        A = sp.csr_matrix((N, N), dtype=np.float32)
        for wi, Ai in zip(w, self.view_adjs):
            if abs(float(wi)) > 1e-6:
                A = A + float(wi) * Ai
        if self.dnsd_conflict_gamma > 0.0 and len(self.view_adjs) >= 2:
            # DNSD: edges present in only 1 view get damped relative to multi-view consensus edges
            supp = sp.csr_matrix((N, N), dtype=np.float32)
            for Ai in self.view_adjs:
                B_bin = Ai.copy()
                B_bin.data = np.ones_like(B_bin.data, dtype=np.float32)
                supp = supp + B_bin
            # Scale each nonzero entry by (1 - gamma) + gamma * (supp / V)
            V_f = float(len(self.view_adjs))
            A_coo = A.tocoo()
            s_vals = np.asarray(supp[A_coo.row, A_coo.col]).ravel()
            scale = (1.0 - self.dnsd_conflict_gamma) + self.dnsd_conflict_gamma * (s_vals / V_f)
            A = sp.csr_matrix((A_coo.data * scale, (A_coo.row, A_coo.col)), shape=(N, N), dtype=np.float32)

        # Symmetric normalization D^{-1/2} A D^{-1/2}
        deg = np.asarray(np.abs(A).sum(axis=1)).ravel()
        inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
        D_inv = sp.diags(inv_sqrt)
        return (D_inv @ A @ D_inv).tocsr()

    @classmethod
    def build_from_views(
        cls,
        view_embs: list[np.ndarray],
        *,
        k_nn: int = 12,
        mutual: bool = True,
        use_dbsn: bool = True,
        dbsn_tau: float = 0.12,
        view_weights: list[float] | None = None,
        cheb_coeffs: tuple[float, ...] = (0.55, 0.30, 0.15),
        dnsd_conflict_gamma: float = 0.25,
        seed: int = 7,
    ) -> "PolyNSDSheafDiffusion":
        """Build 4-view mutual-kNN + DBSN sparse sheaf operators in ~1-2s CPU."""
        adjs: list[sp.csr_matrix] = []
        for vi, E_raw in enumerate(view_embs):
            E = np.asarray(E_raw, dtype=np.float32)
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
            N = E.shape[0]
            dbsn = AnchorBankDBSN.fit(E, n_anchors=min(1500, N), tau=dbsn_tau, n_iters=10, seed=seed + vi) if use_dbsn else None
            E_t = torch.from_numpy(E)
            rows_l: list[np.ndarray] = []
            cols_l: list[np.ndarray] = []
            vals_l: list[np.ndarray] = []
            kk = min(int(k_nn), max(N - 1, 1))
            for i0 in range(0, N, 1024):
                i1 = min(N, i0 + 1024)
                sim = (E_t[i0:i1] @ E_t.T).numpy()
                if dbsn is not None:
                    sim_n = dbsn.normalize_similarity(sim, query_indices=np.arange(i0, i1, dtype=np.int64))
                else:
                    sim_n = sim
                r_loc = np.arange(i1 - i0)
                sim_n[r_loc, r_loc + i0] = -1e9
                top_idx = np.argpartition(-sim_n, kk - 1, axis=1)[:, :kk]
                # Edge weights use positive raw cosine similarity for stable Laplacian spectrum
                raw_w = np.take_along_axis(sim, top_idx, axis=1)
                raw_w = np.maximum(raw_w, 0.0) ** 1.5
                rows_l.append(np.repeat(np.arange(i0, i1, dtype=np.int32), kk))
                cols_l.append(top_idx.astype(np.int32).ravel())
                vals_l.append(raw_w.astype(np.float32).ravel())
            A_dir = sp.csr_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(N, N),
                dtype=np.float32,
            )
            if mutual:
                # Soft mutual-kNN: preserve mutual edges at 1.0, non-mutual at 0.25 (avoids isolated nodes!)
                A_mut = A_dir.minimum(A_dir.T)
                A_sym = 0.75 * A_mut + 0.25 * 0.5 * (A_dir + A_dir.T)
            else:
                A_sym = 0.5 * (A_dir + A_dir.T)
            A_sym.eliminate_zeros()
            adjs.append(A_sym.tocsr())

        vw = np.ones(len(adjs), dtype=np.float32) if view_weights is None else np.asarray(view_weights, dtype=np.float32)
        return cls(adjs, vw, np.asarray(cheb_coeffs, dtype=np.float32), dnsd_conflict_gamma=dnsd_conflict_gamma)

    def diffuse_scores(self, S: np.ndarray, *, cheb_coeffs: tuple[float, ...] | None = None) -> np.ndarray:
        """Apply Chebyshev polynomial sheaf diffusion to `(U, N)` score matrix (or `(N, D)` embeddings)."""
        coeffs = self.cheb_coeffs if cheb_coeffs is None else np.asarray(cheb_coeffs, dtype=np.float32)
        # Operate on `(N, M)` for fast CSR matmul
        transposed = S.shape[0] != self.P_combined.shape[0]
        X0 = np.ascontiguousarray(S.T if transposed else S, dtype=np.float32)
        T_prev = X0
        out = float(coeffs[0]) * T_prev
        if len(coeffs) >= 2:
            T_cur = self.P_combined @ X0
            out = out + float(coeffs[1]) * T_cur
            for k in range(2, len(coeffs)):
                # Exact Chebyshev recurrence T_k(P) X = 2 P T_{k-1} - T_{k-2} (`W2A-BUG-4` fix!)
                T_next = 2.0 * (self.P_combined @ T_cur) - T_prev
                out = out + float(coeffs[k]) * T_next
                T_prev, T_cur = T_cur, T_next
        return np.ascontiguousarray(out.T if transposed else out, dtype=np.float32)


# ---------------------------------------------------------------------------
# 4. A13: Right-Sized SimFSQ Engram vs UltraMemV2-ResMem (`512..2048` slots)
# ---------------------------------------------------------------------------


def _match_fsq_levels_to_slots(n_slots: int) -> tuple[int, ...]:
    """Match `prod(fsq_levels)` to `n_slots` so 100% of memory slots are reachable (`W2A-FK-1` fix)."""
    n = int(n_slots)
    if n <= 64:
        return (4, 4, 4)
    if n <= 256:
        return (4, 4, 4, 4)
    if n <= 512:
        return (4, 4, 4, 4, 2)
    if n <= 1024:
        return (4, 4, 4, 4, 4)
    return (4, 4, 4, 4, 4, 2)


class SimFSQEngramCFResidual(nn.Module):
    """Right-sized Multi-Head SimFSQ Engram (`2601.07372`) predicting CF residual `r_i = z_cf - z_base`.

    Fixes `W2A-FK-1` codebook collapse via `LayerNorm(in_dim)` before orthonormal random projections
    (ensuring `std(x @ Q) == 1.0` regardless of `in_dim`, `temp = 1.0`) and matching `prod(fsq_levels)`
    to `n_slots` (`(4,4,4,4,2)=512`, `(4,4,4,4,4)=1024`) so `>85%` of slots are actively utilized!
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        n_slots: int = 1024,
        n_heads: int = 4,
        fsq_levels: tuple[int, ...] | None = None,
        temp: float = 1.0,
        seed: int = 7,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_slots = int(n_slots)
        self.n_heads = int(n_heads)
        self.temp = float(temp)

        levels = _match_fsq_levels_to_slots(n_slots) if fsq_levels is None else tuple(fsq_levels)
        self.slot_dim = max(32, out_dim // n_heads)
        self.n_bits = len(levels)
        self.in_ln = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.register_buffer("fsq_levels", torch.tensor(levels, dtype=torch.float32))

        g = torch.Generator().manual_seed(seed)
        projs = []
        for _ in range(n_heads):
            M = torch.randn(in_dim, self.n_bits, generator=g)
            Q, _ = torch.linalg.qr(M)
            projs.append(Q)
        self.register_buffer("hash_projs", torch.stack(projs, dim=0))  # (H, D_in, B)

        bases = [1]
        for lv in levels[:-1]:
            bases.append(bases[-1] * lv)
        self.register_buffer("fsq_bases", torch.tensor(bases, dtype=torch.long))
        # Coprime odd multipliers guarantee bijective permutation of [0, n_slots) when prod(levels) == n_slots
        primes = [1, 31, 17, 53, 71, 97]
        self.register_buffer("head_primes", torch.tensor(primes[:n_heads], dtype=torch.long))

        self.tables = nn.Parameter(torch.randn(n_heads, n_slots, self.slot_dim) * 0.01)
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.out_proj = nn.Linear(n_heads * self.slot_dim, out_dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def _compute_slot_indices(self, xf: torch.Tensor) -> torch.Tensor:
        """Compute `(B, H)` balanced FSQ slot indices via unit-variance LayerNorm + quantile-spread CDF."""
        xn = self.in_ln(xf)
        # Orthonormal Q preserves unit variance: std(xn @ Q) == 1.0 regardless of in_dim!
        z = torch.einsum("bd,hdk->bhk", xn, self.hash_projs) / max(self.temp, 1e-3)
        # Normal CDF `0.5 * (1 + erf(z / sqrt(2)))` maps N(0, 1) uniformly onto [0, 1] -> uniform FSQ bins!
        u = 0.5 * (1.0 + torch.erf(z * 0.70710678))
        lv = self.fsq_levels.view(1, 1, -1)
        q_idx = torch.floor(u * lv).long().clamp(min=0)
        q_idx = torch.minimum(q_idx, (self.fsq_levels.long() - 1).view(1, 1, -1))
        code = (q_idx * self.fsq_bases.view(1, 1, -1)).sum(dim=-1)  # (B, H)
        return (code * self.head_primes.view(1, -1)) % self.n_slots

    @torch.no_grad()
    def measure_slot_utilization(self, x: torch.Tensor) -> float:
        """Return mean fraction of active memory slots across heads on input batch `x`."""
        xf = x.reshape(-1, self.in_dim)
        slot_idx = self._compute_slot_indices(xf)
        fracs = [float(torch.unique(slot_idx[:, h]).numel()) / float(self.n_slots) for h in range(self.n_heads)]
        return float(np.mean(fracs))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.in_dim)
        B = xf.shape[0]
        slot_idx = self._compute_slot_indices(xf)  # (B, H)

        h_idx = torch.arange(self.n_heads, device=x.device).view(1, -1).expand(B, -1)
        vals = self.tables[h_idx, slot_idx]  # (B, H, slot_dim)
        gates = torch.sigmoid(self.gate_net(xf)).unsqueeze(-1)  # (B, H, 1)
        gated = (vals * gates).reshape(B, self.n_heads * self.slot_dim)
        res = self.out_proj(gated).reshape(*orig_shape, self.out_dim)
        aux = 1e-4 * (self.tables ** 2).mean()
        return res, aux


class UltraMemV2ResMemCFResidual(nn.Module):
    """Right-sized Tucker `UltraMemV2` (`2508.18756`) + `ResMem` entropy-gated residual (`2611.00450`).

    Decomposes `N_slots = M * M` (`M=24 -> 576`, `M=32 -> 1024`, `M=45 -> 2025` slots) into
    continuous row/col keys `(K_r, K_c)` with Top-K soft attention lookup, load-balancing loss,
    and an entropy confidence gate (`alpha -> 0` on high-entropy OOD queries!).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        grid_m: int = 32,
        key_dim: int = 32,
        val_dim: int = 64,
        top_k: int = 8,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_m = int(grid_m)
        self.n_slots = self.grid_m * self.grid_m
        self.top_k = int(top_k)

        self.q_row = nn.Linear(in_dim, key_dim, bias=False)
        self.q_col = nn.Linear(in_dim, key_dim, bias=False)
        self.k_row = nn.Parameter(torch.randn(grid_m, key_dim) * 0.2)
        self.k_col = nn.Parameter(torch.randn(grid_m, key_dim) * 0.2)
        # Tucker core value table: (M*M, val_dim) -> out_dim
        self.values = nn.Parameter(torch.randn(self.n_slots, val_dim) * 0.01)
        self.out_proj = nn.Linear(val_dim, out_dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

        # ResMem entropy confidence gate: alpha = sigmoid(ent_bias - ent_slope * H_norm)
        self.ent_bias = nn.Parameter(torch.tensor(0.5))
        self.ent_slope = nn.Parameter(torch.tensor(1.5))
        self.log_temp = nn.Parameter(torch.tensor(-0.7))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.in_dim)
        B = xf.shape[0]
        temp = torch.exp(self.log_temp.clamp(-2.0, 1.0))

        qr = F.normalize(self.q_row(xf), dim=-1)
        qc = F.normalize(self.q_col(xf), dim=-1)
        kr = F.normalize(self.k_row, dim=-1)
        kc = F.normalize(self.k_col, dim=-1)

        sr = (qr @ kr.T) / temp  # (B, M)
        sc = (qc @ kc.T) / temp  # (B, M)
        # Product-key grid logits: (B, M, M) -> (B, M*M)
        s_grid = (sr.unsqueeze(2) + sc.unsqueeze(1)).reshape(B, self.n_slots)

        # Top-K continuous soft lookup (`<0.5 ms` CPU for M<=45!)
        tk = min(self.top_k, self.n_slots)
        top_v, top_i = torch.topk(s_grid, k=tk, dim=-1)
        probs = F.softmax(top_v, dim=-1)  # (B, tk)

        # ResMem entropy gate: high entropy => OOD unseen artist => shrink residual cleanly toward 0!
        ent = -(probs * torch.log(probs.clamp(min=1e-6))).sum(dim=-1) / math.log(max(tk, 2))  # [0, 1]
        conf = torch.sigmoid(self.ent_bias - F.softplus(self.ent_slope) * ent).unsqueeze(-1)  # (B, 1)

        vals_k = self.values[top_i]  # (B, tk, val_dim)
        pooled = (probs.unsqueeze(-1) * vals_k).sum(dim=1)  # (B, val_dim)
        res = self.out_proj(conf * pooled).reshape(*orig_shape, self.out_dim)

        # Load-balancing loss across row/col keys (prevents dead slots)
        pr_mean = F.softmax(sr, dim=-1).mean(dim=0)
        pc_mean = F.softmax(sc, dim=-1).mean(dim=0)
        lb_loss = 0.02 * (
            (pr_mean * pr_mean).sum() * self.grid_m - 1.0
            + (pc_mean * pc_mean).sum() * self.grid_m - 1.0
        ) + 1e-4 * (self.values ** 2).mean()
        return res, lb_loss


class Stage2MemoryRanker(nn.Module):
    """Drop-in Stage-2 reranker comparing `SimFSQ Engram` vs `UltraMemV2-ResMem` (`A13`) vs `GloPMLP500`."""

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        mode: str = "ultramem_resmem",
        n_slots: int = 1024,
        hidden_dim: int = 48,
        dropout: float = 0.25,
        stage1_col_idx: int = 0,
        seed: int = 7,
    ):
        super().__init__()
        self.mode = mode
        self.stage1_col_idx = int(stage1_col_idx)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

        self.in_norm = nn.LayerNorm(in_dim)
        if mode == "engram":
            self.mem: nn.Module = SimFSQEngramCFResidual(
                in_dim, hidden_dim, n_slots=n_slots, n_heads=4, seed=seed,
            )
        elif mode == "ultramem_resmem":
            gm = max(16, int(round(math.sqrt(n_slots))))
            self.mem = UltraMemV2ResMemCFResidual(
                in_dim, hidden_dim, grid_m=gm, key_dim=16, val_dim=16, top_k=8,
            )
        else:
            raise ValueError(f"Unknown Stage2MemoryRanker mode: {mode}")

        # Parametric residual path (ResMem: memory complements compact parametric path)
        self.param_branch = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.readout[-1].weight, std=0.01)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        xn = self.in_norm(x)
        h_mem, aux = self.mem(xn)
        h_par = self.param_branch(xn)
        logits = (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.readout(h_par + h_mem).squeeze(-1)
        )
        return logits, aux


# ---------------------------------------------------------------------------
# 5. A11: STRM Looped / Recursive Stage-2 Set Ranker (`2611.23677`)
# ---------------------------------------------------------------------------


def _sparse_artist_group_mean_max(h: torch.Tensor, cand_arts: torch.Tensor | None) -> torch.Tensor:
    """Fast O(B*K) same-artist group-mean context pooling (captures artist competition!)."""
    B, K, D = h.shape
    if cand_arts is None:
        return torch.zeros_like(h)
    # Vectorized within-batch same-artist indicator (B, K, K) -> very fast on GPU for K=500!
    valid = (cand_arts >= 0)  # (B, K)
    same = (cand_arts.unsqueeze(2) == cand_arts.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    # Exclude self so each track sees its same-artist peers!
    eye = torch.eye(K, dtype=torch.bool, device=h.device).unsqueeze(0)
    peers = same & (~eye)
    cnt = peers.float().sum(dim=-1, keepdim=True)  # (B, K, 1)
    peer_sum = torch.bmm(peers.float(), h)  # (B, K, D)
    peer_mean = peer_sum / cnt.clamp(min=1.0)
    return torch.where(cnt > 0.0, peer_mean, torch.zeros_like(h))


class STRMStage2Ranker(nn.Module):
    """Looped weight-tied recursive Stage-2 Set Reranker (`STRM`, `arXiv:2611.23677`).

    Runs `n_steps in {2, 3, 4}` recursive refinement iterations using a single shared residual
    block + learned step embeddings + EMA state damping `h_{t+1} = (1-a)*h_t + a*f(h_t, x, ctx_t)`
    combining sparse same-artist peer pooling and top-20 global slate summary!
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        d_model: int = 32,
        n_steps: int = 3,
        dropout: float = 0.20,
        stage1_col_idx: int = 0,
        use_set_context: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_steps = int(n_steps)
        self.stage1_col_idx = int(stage1_col_idx)
        self.use_set_context = bool(use_set_context)

        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.step_emb = nn.Parameter(torch.randn(n_steps, d_model) * 0.02)
        self.ema_logits = nn.Parameter(torch.zeros(n_steps))

        # Weight-tied recursive refinement cell (matched param budget to GloP-MLP500!)
        ctx_mult = 3 if use_set_context else 1
        self.cell = nn.Sequential(
            nn.Linear(d_model * ctx_mult, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.out_head.weight, std=0.01)
        nn.init.zeros_(self.out_head.bias)

        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, cand_arts: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        h0 = self.in_proj(x)  # (B, K, D)
        h = h0
        for t in range(self.n_steps):
            ht = h + self.step_emb[t].view(1, 1, -1)
            if self.use_set_context:
                # Top-20 slate summary weighted by softmax of current readout
                cur_sc = self.stage1_skip * x[:, :, self.stage1_col_idx] + 0.5 * self.out_head(ht).squeeze(-1)
                w_top = F.softmax(cur_sc * 1.5, dim=-1).unsqueeze(-1)  # (B, K, 1)
                g_ctx = (w_top * ht).sum(dim=1, keepdim=True).expand_as(ht)
                a_ctx = _sparse_artist_group_mean_max(ht, cand_arts)
                upd = self.cell(torch.cat([ht, g_ctx, a_ctx], dim=-1))
            else:
                upd = self.cell(ht)
            alpha = torch.sigmoid(self.ema_logits[t])
            h = (1.0 - alpha) * h + alpha * (h0 + upd)
        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.out_head(h).squeeze(-1)
        )


# ---------------------------------------------------------------------------
# 6. A09: Taste2LoRA Multi-Slot History-to-LoRA Hypernetwork (`2602.15902`)
# ---------------------------------------------------------------------------


class Taste2LoRAStage2Ranker(nn.Module):
    """Coordinate-invariant Multi-Slot (`S=2`) `Taste2LoRA` hypernetwork (`A09`).

    Encodes coordinate-invariant user-history summary tokens (`u_hist_stats: (B, L_h, D_h)`)
    through `S=2` Perceiver latent slots (eliminating single-slot distractor interference,
    `2611.30825`) and generates a zero-init rank-`r` per-user LoRA residual adapter `(A_u, B_u)`
    modulating `GloP-MLP500`'s first hidden layer!
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        hist_feat_dim: int = 8,
        *,
        hidden_dim: int = 64,
        lora_rank: int = 4,
        n_slots: int = 2,
        dropout: float = 0.25,
        stage1_col_idx: int = 0,
        lora_l2: float = 1e-3,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.lora_rank = int(lora_rank)
        self.n_slots = int(n_slots)
        self.stage1_col_idx = int(stage1_col_idx)
        self.lora_l2 = float(lora_l2)

        # Base GloP-MLP500 backbone
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln2 = nn.LayerNorm(hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        nn.init.normal_(self.fc3.weight, std=0.01)
        nn.init.zeros_(self.fc3.bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

        # Multi-Slot Perceiver History Encoder (coordinate-invariant!)
        self.slot_dim = 32
        self.hist_in = nn.Sequential(nn.Linear(hist_feat_dim, self.slot_dim), nn.LayerNorm(self.slot_dim), nn.GELU())
        self.slots = nn.Parameter(torch.randn(1, n_slots, self.slot_dim) * 0.1)
        self.q_proj = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.k_proj = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.v_proj = nn.Linear(self.slot_dim, self.slot_dim, bias=False)

        # Hypernetwork emitting per-user rank-r LoRA (A_u: in_dim x r, B_u: r x hidden_dim) + slot router
        hyper_in = n_slots * self.slot_dim
        self.hyper_a = nn.Linear(hyper_in, in_dim * lora_rank)
        self.hyper_b = nn.Linear(hyper_in, lora_rank * hidden_dim)
        self.hyper_lin = nn.Linear(hyper_in, in_dim)
        # Zero-init B and hyper_lin so initial behavior == exact GloP-MLP500!
        nn.init.normal_(self.hyper_a.weight, std=0.02)
        nn.init.zeros_(self.hyper_a.bias)
        nn.init.zeros_(self.hyper_b.weight)
        nn.init.zeros_(self.hyper_b.bias)
        nn.init.zeros_(self.hyper_lin.weight)
        nn.init.zeros_(self.hyper_lin.bias)

    def forward(
        self,
        x: torch.Tensor,
        u_hist_stats: torch.Tensor | None = None,
        u_hist_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, F_dim = x.shape
        if u_hist_stats is not None:
            hv = self.hist_in(u_hist_stats)  # (B, L_h, Ds)
            q = self.q_proj(self.slots).expand(B, -1, -1)  # (B, S, Ds)
            k = self.k_proj(hv)  # (B, L_h, Ds)
            v = self.v_proj(hv)
            att = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.slot_dim)  # (B, S, L_h)
            if u_hist_mask is not None:
                att = att.masked_fill(~u_hist_mask.unsqueeze(1), -1e4)
            w_att = F.softmax(att, dim=-1)
            z_slots = torch.bmm(w_att, v).reshape(B, -1)  # (B, S*Ds)
        else:
            z_slots = self.slots.reshape(1, -1).expand(B, -1)

        A_u = self.hyper_a(z_slots).reshape(B, F_dim, self.lora_rank)  # (B, F, r)
        B_u = self.hyper_b(z_slots).reshape(B, self.lora_rank, self.hidden_dim)  # (B, r, H)
        d_lin = self.hyper_lin(z_slots)  # (B, F)

        # Apply base + rank-r LoRA modulation: x @ W1^T + (x @ A_u) @ B_u / r
        h1 = self.fc1(x) + torch.bmm(torch.bmm(x, A_u), B_u) / float(self.lora_rank)
        h = self.drop(F.gelu(self.ln1(h1)))
        h = F.gelu(self.ln2(self.fc2(h)))
        lin_term = self.lin(x).squeeze(-1) + 0.25 * (x * d_lin.unsqueeze(1)).sum(dim=-1)
        logits = self.stage1_skip * x[:, :, self.stage1_col_idx] + lin_term + 0.5 * self.fc3(h).squeeze(-1)

        aux = self.lora_l2 * ((A_u ** 2).mean() + (B_u ** 2).mean() + (d_lin ** 2).mean())
        return logits, aux


# ---------------------------------------------------------------------------
# 7. A10: Mini-TastePFN (Coordinate-Free Cross-Attention) & Mini-WHALE
# ---------------------------------------------------------------------------


class MiniTastePFNRanker(nn.Module):
    """Coordinate-free factorized in-context cross-attention ranker (`Mini-TastePFN`, `A10`).

    Candidate tokens (`K=500`) cross-attend over `L_h <= 32` ACT-R-top history plays using
    ONLY coordinate-free pairwise candidate-to-history multi-stream similarities `(B, K, L_h, V_pair)`
    (zero absolute catalog coordinates -> impossible to memorize warm tracks!).
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        pair_dim: int = 5,
        *,
        d_model: int = 32,
        n_heads: int = 4,
        hidden_dim: int = 64,
        dropout: float = 0.20,
        stage1_col_idx: int = 0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.pair_dim = int(pair_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.stage1_col_idx = int(stage1_col_idx)

        # Pairwise interaction token encoder: (B, K, L_h, pair_dim) -> (B, K, L_h, d_model)
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Candidate query projection -> attends over its own L_h history interaction tokens!
        self.cand_q = nn.Linear(in_dim, d_model)
        self.attn_score = nn.Linear(d_model, n_heads)
        self.val_proj = nn.Linear(d_model, d_model)

        # Multi-head fusion + GloP backbone
        self.fuse_net = nn.Sequential(
            nn.Linear(in_dim + d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.fuse_net[-1].weight, std=0.01)
        nn.init.zeros_(self.fuse_net[-1].bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x: torch.Tensor,
        pair_sims: torch.Tensor | None = None,
        u_hist_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        B, K, _ = x.shape
        if pair_sims is not None:
            # pair_sims: (B, K, L_h, pair_dim)
            L_h = pair_sims.shape[2]
            hp = self.pair_enc(pair_sims)  # (B, K, L_h, D)
            cq = self.cand_q(x).unsqueeze(2)  # (B, K, 1, D)
            # Coordinate-free cross-attention: score each history item conditioned on candidate features
            att_logits = self.attn_score(torch.tanh(hp + cq))  # (B, K, L_h, H)
            if u_hist_mask is not None:
                att_logits = att_logits.masked_fill(~u_hist_mask.view(B, 1, L_h, 1), -1e4)
            w = F.softmax(att_logits, dim=2)  # (B, K, L_h, H)
            v = self.val_proj(hp).view(B, K, L_h, self.n_heads, self.d_model // self.n_heads)
            ctx = (w.unsqueeze(-1) * v).sum(dim=2).reshape(B, K, self.d_model)  # (B, K, D)
        else:
            ctx = torch.zeros(B, K, self.d_model, device=x.device, dtype=x.dtype)

        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.fuse_net(torch.cat([x, ctx], dim=-1)).squeeze(-1)
        )


class MiniWHALERanker(nn.Module):
    """Compact `Wukong` low-rank FM interaction + `HSTU` SiLU pointwise gating ranker (`A10`)."""

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        d_emb: int = 32,
        n_fm: int = 16,
        dropout: float = 0.25,
        stage1_col_idx: int = 0,
    ):
        super().__init__()
        self.stage1_col_idx = int(stage1_col_idx)
        self.in_norm = nn.LayerNorm(in_dim)
        # Wukong Linear Compression Block (LCB) + Factorization Machine Block (FMB)
        self.lcb = nn.Linear(in_dim, d_emb)
        self.fm_u = nn.Linear(in_dim, n_fm, bias=False)
        self.fm_v = nn.Linear(in_dim, n_fm, bias=False)
        # HSTU-style SiLU pointwise gated residual block
        self.hstu_u = nn.Linear(d_emb + n_fm, d_emb)
        self.hstu_v = nn.Linear(d_emb + n_fm, d_emb)
        self.drop = nn.Dropout(dropout)
        self.out_head = nn.Sequential(nn.LayerNorm(d_emb), nn.SiLU(), nn.Linear(d_emb, 1))
        nn.init.normal_(self.out_head[-1].weight, std=0.01)
        nn.init.zeros_(self.out_head[-1].bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        xn = self.in_norm(x)
        h_lin = F.silu(self.lcb(xn))
        h_fm = self.fm_u(xn) * self.fm_v(xn)  # explicit 2nd-order cross-feature interactions!
        h_cat = torch.cat([h_lin, h_fm], dim=-1)
        h_gate = self.drop(F.silu(self.hstu_u(h_cat)) * self.hstu_v(h_cat))
        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.out_head(h_gate).squeeze(-1)
        )


# ---------------------------------------------------------------------------
# 8. A14: 1-Step MeanFlow / DiffCold Multi-Hypothesis Cold-Start Generator
# ---------------------------------------------------------------------------


class MeanFlowDiffCold(nn.Module):
    """Conditional Flow Matching ODE (`DiffCold`, `A14`) multi-hypothesis cold-start CF generator.

    Fixes `W2A-FK-2` mode collapse by training an exact Conditional Flow Matching velocity field
    `v_theta(z_t, t, c) -> x1 - z_0` along rectified paths `z_t = (1 - t) * z_0 + t * x1` and
    integrating `M=4` orthogonal deterministic latent seeds via 4-step Heun/midpoint ODE (`<1 ms` CPU)
    so hypotheses span genuinely diverse posterior CF modes (`mean pairwise cos < 0.70`)!
    """

    def __init__(self, cond_dim: int, target_dim: int, *, hidden_dim: int = 384, dropout: float = 0.15):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.target_dim = int(target_dim)
        self.cond_proj = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.xt_proj = nn.Linear(target_dim, hidden_dim)
        self.time_proj = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, target_dim)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, r: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict instantaneous flow velocity `v_theta(z_t, t, cond)`."""
        tr = torch.stack([t, r], dim=-1)
        h = self.cond_proj(cond) + self.xt_proj(z_t) + self.time_proj(tr)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)

    @torch.no_grad()
    def sample_hypotheses(
        self,
        cond: np.ndarray,
        *,
        n_hyp: int = 4,
        n_ode_steps: int = 4,
        noise_scale: float = 0.85,
        seed: int = 7,
        device: torch.device | str = "cpu",
    ) -> np.ndarray:
        """Integrate `M=n_hyp` orthogonal seeds from `t=0 -> 1` via 4-step Heun ODE (`<1 ms` CPU)."""
        dev = torch.device(device)
        was_dev = next(self.parameters()).device
        if was_dev != dev:
            self.to(dev)
        self.eval()
        N = cond.shape[0]
        # Deterministic orthogonal unit-sphere latent seeds scaled to `noise_scale` (matched to unit-norm target!)
        g = torch.Generator().manual_seed(seed)
        raw_eps = torch.randn(n_hyp, self.target_dim, generator=g)
        q_eps, _ = torch.linalg.qr(raw_eps.T)
        seeds = (q_eps.T[:n_hyp] * float(noise_scale)).to(dev)  # (M, D), ||seed|| = noise_scale

        out = np.zeros((N, n_hyp, self.target_dim), dtype=np.float32)
        dt = 1.0 / float(max(int(n_ode_steps), 1))
        for i0 in range(0, N, 2048):
            i1 = min(N, i0 + 2048)
            cb = torch.from_numpy(np.asarray(cond[i0:i1], dtype=np.float32)).to(dev)
            b_n = cb.shape[0]
            for m in range(n_hyp):
                z = seeds[m].unsqueeze(0).expand(b_n, -1).clone()
                for s in range(int(n_ode_steps)):
                    t0 = torch.full((b_n,), s * dt, device=dev)
                    t_mid = torch.full((b_n,), (s + 0.5) * dt, device=dev)
                    v0 = self.forward(z, t0, t0, cb)
                    z_mid = z + 0.5 * dt * v0
                    v_mid = self.forward(z_mid, t_mid, t_mid, cb)
                    z = z + dt * v_mid
                out[i0:i1, m] = F.normalize(z, dim=-1).detach().cpu().numpy()
        if was_dev != dev:
            self.to(was_dev)
        return out


def train_meanflow_diffcold(
    cond_tr: np.ndarray,
    target_tr: np.ndarray,
    *,
    cond_val: np.ndarray | None = None,
    target_val: np.ndarray | None = None,
    ips_weights: np.ndarray | None = None,
    hidden_dim: int = 384,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 0.03,
    fd_cov_weight: float = 0.15,
    noise_scale: float = 0.85,
    n_hyp: int = 4,
    diversity_weight: float = 0.15,
    seed: int = 7,
    device: torch.device | str | None = None,
) -> tuple[MeanFlowDiffCold, dict]:
    """Train Multi-Hypothesis Conditional Flow (`W2A-FK-2` fix: Best-of-M mode specialization + diversity).

    Combines rectified Flow Matching velocity loss with a Winner-Takes-All (Best-of-M) multi-seed
    endpoint objective + pairwise orthogonality diversity penalty across the `M=4` fixed orthogonal
    latent seeds so distinct seeds specialize to distinct conditional CF modes (`mean pairwise cos < 0.70`)
    instead of collapsing to the deterministic conditional mean!
    """
    dev = pick_torch_device(True) if device is None else torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    N, D_c = cond_tr.shape
    D_t = target_tr.shape[1]
    model = MeanFlowDiffCold(D_c, D_t, hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Fixed orthogonal latent seeds matching `sample_hypotheses`!
    g = torch.Generator().manual_seed(seed)
    raw_eps = torch.randn(n_hyp, D_t, generator=g)
    q_eps, _ = torch.linalg.qr(raw_eps.T)
    fixed_seeds = (q_eps.T[:n_hyp] * float(noise_scale)).to(dev)  # (M, D_t)

    C_t = torch.from_numpy(np.asarray(cond_tr, dtype=np.float32)).to(dev)
    X_t = F.normalize(torch.from_numpy(np.asarray(target_tr, dtype=np.float32)).to(dev), dim=-1)
    W_t = torch.from_numpy(np.asarray(ips_weights, dtype=np.float32)).to(dev) if ips_weights is not None else torch.ones(N, device=dev)
    W_t = W_t / W_t.mean().clamp(min=1e-6)

    best_obj = -1e9
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(N)
        for i0 in range(0, N, batch_size):
            idx = perm[i0 : i0 + batch_size]
            cb = C_t[idx]
            x1 = X_t[idx]
            wb = W_t[idx]
            B = cb.shape[0]

            # 1. Standard Flow Matching velocity supervision along t in (0, 1)
            z0_rand = F.normalize(torch.randn_like(x1), dim=-1) * float(noise_scale)
            t = torch.rand(B, device=dev)
            z_t = (1.0 - t.unsqueeze(1)) * z0_rand + t.unsqueeze(1) * x1
            v_pred = model(z_t, t, t, cb)
            loss_fm = (wb * ((v_pred - (x1 - z0_rand)) ** 2).sum(dim=-1)).mean()

            # 2. Multi-Hypothesis Winner-Takes-All (Best-of-M) over the M orthogonal latent seeds (2-step midpoint!)
            hyps_l: list[torch.Tensor] = []
            t0 = torch.zeros(B, device=dev)
            t_mid = torch.full((B,), 0.5, device=dev)
            for m in range(n_hyp):
                zm = fixed_seeds[m].unsqueeze(0).expand(B, -1)
                v0 = model(zm, t0, t0, cb)
                z_m = zm + 0.5 * v0
                vm = model(z_m, t_mid, t_mid, cb)
                hyps_l.append(F.normalize(zm + vm, dim=-1))
            H_b = torch.stack(hyps_l, dim=1)  # (B, M, D_t)
            cos_m = (H_b * x1.unsqueeze(1)).sum(dim=-1)  # (B, M)
            # Soft-WTA (best hypothesis gets ~80% gradient, others get 20% to prevent dead modes!)
            best_cos = cos_m.max(dim=1).values
            mean_cos = cos_m.mean(dim=1)
            loss_wta = (wb * (1.0 - (0.80 * best_cos + 0.20 * mean_cos))).mean()

            # Explicit inter-hypothesis diversity penalty (pushes pairwise cos below 0.50!)
            gram = torch.bmm(H_b, H_b.transpose(1, 2))  # (B, M, M)
            off_m = ~torch.eye(n_hyp, dtype=torch.bool, device=dev).unsqueeze(0)
            loss_div = F.relu(gram[off_m.expand_as(gram)] - 0.45).mean()

            loss = 0.25 * loss_fm + loss_wta + float(diversity_weight) * loss_div
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if cond_val is not None and target_val is not None and (ep % 5 == 0 or ep == epochs):
            hyps = model.sample_hypotheses(cond_val, n_hyp=n_hyp, noise_scale=noise_scale, seed=seed, device=dev)
            tv = target_val / np.maximum(np.linalg.norm(target_val, axis=1, keepdims=True), 1e-8)
            cos_v = np.einsum("nmd,nd->nm", hyps, tv)
            val_obj = float(0.35 * cos_v.mean() + 0.65 * cos_v.max(axis=1).mean())
            if val_obj > best_obj:
                best_obj = val_obj
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if cond_val is not None and target_val is not None:
        model.load_state_dict(best_st)
    model = model.cpu()
    model.eval()
    return model, {"best_val_cos": round(float(best_obj), 5), "n_params": int(sum(p.numel() for p in model.parameters()))}


def score_multi_hypothesis_lse(
    W_users: np.ndarray,
    hyps: np.ndarray,
    *,
    tau: float = 0.12,
) -> np.ndarray:
    """Score `(U, N)` users against `(N, M, D)` multi-hypothesis embeddings via `tau * LogSumExp_m`."""
    # W_users: (U, D), hyps: (N, M, D)
    U, D = W_users.shape
    N, M, _ = hyps.shape
    W_t = torch.from_numpy(np.ascontiguousarray(W_users, dtype=np.float32))
    H_t = torch.from_numpy(np.ascontiguousarray(hyps, dtype=np.float32))  # (N, M, D)
    # Compute (U, N, M) in chunks
    inv_t = 1.0 / max(float(tau), 1e-3)
    out = np.zeros((U, N), dtype=np.float32)
    H_flat = H_t.reshape(N * M, D)
    for i0 in range(0, U, 256):
        i1 = min(U, i0 + 256)
        sc = (W_t[i0:i1] @ H_flat.T).reshape(i1 - i0, N, M)
        out[i0:i1] = (float(tau) * torch.logsumexp(sc * inv_t, dim=-1) - float(tau) * math.log(M)).numpy()
    return out


# ---------------------------------------------------------------------------
# 9. A50: DealRank 16x32 Parallel Listwise Reranker + AnchorQE + Moirai-Q + Condorcet-Nash
# ---------------------------------------------------------------------------


class DealRank16x32Ranker(nn.Module):
    """`DealRank` `16x32` parallel listwise cross-candidate reranker (`arXiv:2611.22392`, `<5 ms` CPU).

    Stratifies Top-K candidates (`K <= 512`) into `16` interleaved buckets of `32` candidates
    so each bucket spans top/mid/tail ranks, runs 1-layer multi-head self-attention inside every
    32-item bucket in parallel (`16x` fewer attention FLOPs than full `500x500`!), then runs
    one `1x32` Championship Round on the top-2 winners from each bucket!
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        d_model: int = 32,
        n_heads: int = 4,
        n_buckets: int = 16,
        bucket_size: int = 32,
        dropout: float = 0.20,
        stage1_col_idx: int = 0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_buckets = int(n_buckets)
        self.bucket_size = int(bucket_size)
        self.stage1_col_idx = int(stage1_col_idx)

        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.bucket_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.b_ln1 = nn.LayerNorm(d_model)
        self.b_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.b_ln2 = nn.LayerNorm(d_model)
        self.bucket_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.bucket_head.weight, std=0.01)
        nn.init.zeros_(self.bucket_head.bias)

        # Championship round over Top-32 finalists (top-2 from each of 16 buckets!)
        self.champ_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.c_ln = nn.LayerNorm(d_model)
        self.champ_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.champ_head.weight, std=0.01)
        nn.init.zeros_(self.champ_head.bias)

        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        B, K, F_dim = x.shape
        NB, BS = self.n_buckets, self.bucket_size
        K_pad = NB * BS

        h = self.in_proj(x)  # (B, K, D)
        if K < K_pad:
            pad_len = K_pad - K
            h_pad = F.pad(h, (0, 0, 0, pad_len))
            valid_pad = torch.cat([
                torch.ones(B, K, dtype=torch.bool, device=x.device),
                torch.zeros(B, pad_len, dtype=torch.bool, device=x.device),
            ], dim=1)
        else:
            h_pad = h[:, :K_pad]
            valid_pad = torch.ones(B, K_pad, dtype=torch.bool, device=x.device)

        # Interleaved dealing (deal 1 card per bucket round-robin -> balanced buckets!)
        # Index (b_idx, slot) corresponds to original position slot * NB + b_idx
        h_deal = h_pad.view(B, BS, NB, self.d_model).transpose(1, 2).reshape(B * NB, BS, self.d_model)
        v_deal = valid_pad.view(B, BS, NB).transpose(1, 2).reshape(B * NB, BS)

        attn_out, _ = self.bucket_attn(h_deal, h_deal, h_deal, key_padding_mask=~v_deal, need_weights=False)
        hb = self.b_ln1(h_deal + attn_out)
        hb = self.b_ln2(hb + self.b_ffn(hb))  # (B*NB, BS, D)

        # Un-deal back to (B, K, D)
        h_un = hb.view(B, NB, BS, self.d_model).transpose(1, 2).reshape(B, K_pad, self.d_model)[:, :K]
        base_logits = (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.bucket_head(h_un).squeeze(-1)
        )

        # Championship round: take top-2 from each bucket (= 32 finalists) for cross-bucket comparison!
        k_fin = min(2, BS)
        b_scores = F.pad(base_logits, (0, max(0, K_pad - K)), value=-1e4)[:, :K_pad]
        b_scores = b_scores.view(B, BS, NB).transpose(1, 2)  # (B, NB, BS)
        _, top_slot = torch.topk(b_scores, k=k_fin, dim=-1)  # (B, NB, 2)
        b_ids = torch.arange(NB, device=x.device).view(1, NB, 1)
        raw_fin_pos = (top_slot * NB + b_ids).reshape(B, NB * k_fin)
        valid_fin = raw_fin_pos < K
        fin_pos = raw_fin_pos.clamp(max=K - 1)  # (B, 32)

        h_fin = torch.gather(h_un, 1, fin_pos.unsqueeze(-1).expand(-1, -1, self.d_model))
        c_out, _ = self.champ_attn(h_fin, h_fin, h_fin, key_padding_mask=~valid_fin, need_weights=False)
        c_h = self.c_ln(h_fin + c_out)
        c_delta = 0.25 * self.champ_head(c_h).squeeze(-1) * valid_fin.float()  # (B, 32)

        final_logits = base_logits.clone()
        final_logits.scatter_add_(1, fin_pos, c_delta)
        return final_logits


def anchor_qe_prf_score(
    emb: np.ndarray,
    W_users: np.ndarray,
    user_seen_masks: list[np.ndarray],
    pop_counts: np.ndarray,
    *,
    top_m: int = 10,
    alpha_max: float = 0.25,
    coh_thresh: float = 0.45,
    coh_temp: float = 0.10,
    ips_power: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-train Anchor-Calibrated IPS-Weighted Pseudo-Relevance Feedback (`AnchorQE`, `2608.25521`).

    For each user anchor `w_0`, retrieves top-`m` unseen catalog tracks, weights them by
    inverse popularity (`IPS`) to prevent mainstream drift, and gates interpolation `alpha_u`
    by top-`m` pairwise coherence (`alpha_u -> 0` on dispersed users). Returns `(W_prf, alphas)`.
    """
    E = np.ascontiguousarray(emb, dtype=np.float32)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    U, D = W_users.shape
    N = E.shape[0]
    ips_w = (1.0 / np.power(np.maximum(pop_counts, 1.0), float(ips_power))).astype(np.float64)
    ips_w /= max(float(np.median(ips_w[pop_counts > 0])) if np.any(pop_counts > 0) else 1.0, 1e-6)
    ips_w = np.clip(ips_w, 0.25, 4.0)

    W_prf = np.zeros_like(W_users, dtype=np.float32)
    alphas = np.zeros(U, dtype=np.float32)
    sc_all = (W_users.astype(np.float32) @ E.T)

    for u in range(U):
        w0 = W_users[u].astype(np.float64)
        wn = float(np.linalg.norm(w0))
        if wn < 1e-8:
            W_prf[u] = W_users[u]
            continue
        w0_u = w0 / wn
        sc_u = sc_all[u].copy()
        if user_seen_masks[u] is not None and len(user_seen_masks[u]) == N:
            sc_u[user_seen_masks[u]] = -1e9
        m_eff = min(int(top_m), N)
        idx = np.argpartition(-sc_u, m_eff - 1)[:m_eff]
        Xm = E[idx].astype(np.float64)
        # Coherence of top-m pseudo-relevant hits (off-diagonal mean cosine)
        gram = Xm @ Xm.T
        coh = float((gram.sum() - np.trace(gram)) / max(m_eff * (m_eff - 1), 1))
        # Smooth coherence gate: high alpha ONLY when pseudo-hits are tightly coherent
        sig = 1.0 / (1.0 + math.exp(-(coh - float(coh_thresh)) / max(float(coh_temp), 1e-3)))
        alpha_u = float(alpha_max) * sig
        alphas[u] = alpha_u

        # IPS-weighted PRF centroid
        pw = ips_w[idx] * np.maximum(sc_u[idx], 0.0)
        if float(pw.sum()) <= 1e-12:
            pw = ips_w[idx]
        c_prf = (pw @ Xm) / max(float(pw.sum()), 1e-12)
        cn = float(np.linalg.norm(c_prf))
        if cn > 1e-8:
            c_prf /= cn
            w_new = (1.0 - alpha_u) * w0_u + alpha_u * c_prf
            w_new /= max(float(np.linalg.norm(w_new)), 1e-8)
            W_prf[u] = (w_new * wn).astype(np.float32)
        else:
            W_prf[u] = W_users[u]

    return W_prf, alphas


class MoiraiQuantileGloP(nn.Module):
    """`Moirai 2.0` 5-quantile uncertainty head (`[q10, q25, q50, q75, q90]`) on `GloPMLP500` (`2511.11698`).

    Outputs median `q50` plus asymmetric upside `(q90 - q50)` and downside `(q50 - q10)` spreads,
    trained jointly with Cap-Feasible LambdaRank (on `q50`) + monotonic pinball quantile loss!
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        stage1_col_idx: int = 0,
        upside_c: float = 0.0,
        downside_d: float = 0.0,
    ):
        super().__init__()
        self.stage1_col_idx = int(stage1_col_idx)
        self.upside_c = float(upside_c)
        self.downside_d = float(downside_d)
        self.quantiles = (0.10, 0.25, 0.50, 0.75, 0.90)

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        # Predict q50 directly + positive increments (d_lo1, d_lo2, d_hi1, d_hi2) to enforce monotonicity!
        self.q_head = nn.Linear(hidden_dim // 2, 5)
        nn.init.normal_(self.q_head.weight, std=0.01)
        nn.init.zeros_(self.q_head.bias)
        self.lin = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.stage1_skip = nn.Parameter(torch.tensor(1.0))

    def predict_quantiles(self, x: torch.Tensor) -> torch.Tensor:
        """Return monotonic `(B, K, 5)` quantiles `[q10, q25, q50, q75, q90]`."""
        base = self.stage1_skip * x[:, :, self.stage1_col_idx] + self.lin(x).squeeze(-1)
        raw = self.q_head(self.net(x))  # (B, K, 5)
        q50 = base + 0.5 * raw[:, :, 2]
        d_lo1 = 0.15 * F.softplus(raw[:, :, 1])
        d_lo2 = 0.15 * F.softplus(raw[:, :, 0])
        d_hi1 = 0.15 * F.softplus(raw[:, :, 3])
        d_hi2 = 0.15 * F.softplus(raw[:, :, 4])
        q25 = q50 - d_lo1
        q10 = q25 - d_lo2
        q75 = q50 + d_hi1
        q90 = q75 + d_hi2
        return torch.stack([q10, q25, q50, q75, q90], dim=-1)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        qs = self.predict_quantiles(x)
        q10, q50, q90 = qs[:, :, 0], qs[:, :, 2], qs[:, :, 4]
        return q50 + self.upside_c * (q90 - q50) - self.downside_d * (q50 - q10)


def moirai_pinball_aux_loss(
    model: MoiraiQuantileGloP,
    xb: torch.Tensor,
    yb: torch.Tensor,
    logits: torch.Tensor,
    vm: torch.Tensor | None,
) -> torch.Tensor:
    """Pinball quantile calibration loss on continuous smooth affinity target (`W2A-BUG-4` fix)."""
    qs = model.predict_quantiles(xb)  # (B, K, 5)
    # Continuous smooth target combining Stage-1 z-score and standardized graded plays so sparse
    # 2% positives do NOT collapse q10..q90 to a single constant negative value!
    y_z = (yb - yb.mean(dim=1, keepdim=True)) / (yb.std(dim=1, keepdim=True) + 1e-4)
    s1_z = xb[:, :, model.stage1_col_idx]
    y_tgt = 0.60 * s1_z + 0.40 * y_z
    q_levels = torch.tensor(model.quantiles, device=xb.device, dtype=xb.dtype).view(1, 1, 5)
    err = y_tgt.unsqueeze(-1) - qs
    pinball = torch.maximum(q_levels * err, (q_levels - 1.0) * err)
    if vm is not None:
        pinball = pinball * vm.unsqueeze(-1).float()
        return 0.12 * (pinball.sum() / vm.float().sum().clamp(min=1.0))
    return 0.12 * pinball.mean()


def condorcet_nash_select(
    rel_scores: np.ndarray,
    pure_audio_scores: np.ndarray,
    atyp_match_scores: np.ndarray,
    cand_indices: np.ndarray,
    emb: np.ndarray,
    arts: np.ndarray,
    *,
    user_history_emb: np.ndarray | None = None,
    user_history_weights: np.ndarray | None = None,
    top_k: int = 20,
    pool_limit: int = 160,
    max_per_artist: int | None = 2,
    facet_weights: tuple[float, float, float, float, float] = (0.55, 0.15, 0.15, 0.07, 0.08),
    nash_iters: int = 25,
    nash_eta: float = 0.6,
    temp: float = 0.5,
) -> np.ndarray:
    """Low-rank 5-facet Condorcet-to-Nash Maximal Lottery crate selection (`A36`, `2503.10990`).

    Forms a low-noise `M x M` skew-symmetric pairwise dominance matrix from 5 calibrated facets
    `(stage2_rel, pure_audio, minority_mode_fit, atyp_match, artist_freshness)`, solves for the
    Nash / Maximal Lottery `p*` via multiplicative weights (`<0.5 ms` CPU), and selects Top-K
    with exact `max_per_artist` enforcement.
    """
    if len(cand_indices) == 0 or top_k <= 0:
        return np.zeros(0, dtype=np.int64)

    c_sc = rel_scores[cand_indices].astype(np.float64)
    m_lim = min(int(pool_limit), len(cand_indices))
    if len(cand_indices) > m_lim:
        part = np.argpartition(-c_sc, m_lim - 1)[:m_lim]
        ord_p = part[np.argsort(-c_sc[part], kind="mergesort")]
        pool = cand_indices[ord_p]
    else:
        pool = cand_indices[np.argsort(-c_sc, kind="mergesort")]

    M = len(pool)

    def _zn(v: np.ndarray) -> np.ndarray:
        return (v - v.mean()) / (v.std() + 1e-6)

    f_rel = _zn(rel_scores[pool].astype(np.float64))
    f_aud = _zn(pure_audio_scores[pool].astype(np.float64))
    f_atyp = _zn(atyp_match_scores[pool].astype(np.float64))

    # Facet 3: minority listening-mode affinity (helps Q4 / multi-genre users!)
    E_pool = np.asarray(emb[pool], dtype=np.float64)
    E_pool = E_pool / np.maximum(np.linalg.norm(E_pool, axis=1, keepdims=True), 1e-8)
    if user_history_emb is not None and len(user_history_emb) >= 6:
        H = np.asarray(user_history_emb, dtype=np.float64)
        H = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
        # Inverse-density weighting on history items -> emphasizes minority taste modes
        hh = H @ H.T
        dens = np.mean(np.maximum(hh, 0.0), axis=1)
        min_w = 1.0 / np.maximum(dens, 0.1)
        min_w /= min_w.sum()
        # Top-3 similarity to minority-weighted history tracks
        sim_eh = E_pool @ H.T
        f_mode = _zn(sim_eh @ min_w)
    else:
        f_mode = f_aud

    # Facet 5: artist freshness (inverse multiplicity inside pool)
    p_arts = arts[pool]
    _, inv, cnts = np.unique(p_arts, return_inverse=True, return_counts=True)
    f_fresh = _zn(1.0 / np.sqrt(cnts[inv].astype(np.float64)))

    facets = [f_rel, f_aud, f_mode, f_atyp, f_fresh]
    fw = np.asarray(facet_weights, dtype=np.float64)
    fw /= max(fw.sum(), 1e-8)

    # Skew-symmetric tournament win matrix W_ij = sum_f w_f * tanh((f_i - f_j) / temp)
    W_tour = np.zeros((M, M), dtype=np.float64)
    inv_t = 1.0 / max(float(temp), 1e-3)
    for wf, fv in zip(fw, facets):
        if wf > 0.0:
            W_tour += wf * np.tanh((fv[:, None] - fv[None, :]) * inv_t)

    # Multiplicative weights update for symmetric zero-sum Nash equilibrium (Maximal Lottery p*)
    p = np.full(M, 1.0 / M, dtype=np.float64)
    p_avg = np.zeros(M, dtype=np.float64)
    for _ in range(int(nash_iters)):
        payoff = W_tour @ p
        log_p = np.log(np.maximum(p, 1e-12)) + float(nash_eta) * payoff
        log_p -= log_p.max()
        p = np.exp(log_p)
        p /= p.sum()
        p_avg += p
    p_star = p_avg / max(int(nash_iters), 1)

    # Blend Nash equilibrium probability with relevance tie-breaker + enforce artist cap
    comb = np.log(np.maximum(p_star, 1e-12)) + 0.35 * f_rel
    order = np.argsort(-comb, kind="mergesort")
    if max_per_artist is None or max_per_artist <= 0:
        return pool[order[:top_k]]
    sel: list[int] = []
    acnt: dict[int, int] = {}
    for j in order:
        gidx = int(pool[j])
        a = int(arts[gidx])
        c = acnt.get(a, 0)
        if c < max_per_artist:
            sel.append(gidx)
            acnt[a] = c + 1
            if len(sel) >= top_k:
                break
    return np.asarray(sel, dtype=np.int64)


# ---------------------------------------------------------------------------
# 10. A18: Kernel Ridge Attention (KRA) Selective Forgetting (`2611.23896`) & GemiRec
# ---------------------------------------------------------------------------


def compute_kra_event_weights(
    emb: np.ndarray,
    event_indices: np.ndarray,
    event_timestamps: np.ndarray,
    *,
    event_weights: np.ndarray | None = None,
    half_life_days: float = 45.0,
    shift_forget_gamma: float = 0.35,
    window_size: int = 20,
    shift_cos_thresh: float = 0.25,
    ema_beta: float = 0.25,
    static_floor: float = 0.15,
    cutoff_ts: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute session/window-level KRA selective-forgetting weights (`W2A-BUG-2` fix).

    Applies `shift_forget_gamma` strictly on 20-track rolling session windows when `cos < shift_cos_thresh`
    (never on noisy single-track transitions!) and retains a `static_floor` long-term anchor so
    `half_life_days` remains active and `eff_n` never collapses to `<1%` of history.
    Returns `(sorted_indices, eff_weights, eff_n)`.
    """
    E = np.asarray(emb, dtype=np.float64)
    ord_t = np.argsort(event_timestamps, kind="mergesort")
    idxs = np.asarray(event_indices, dtype=np.int64)[ord_t]
    ts = np.asarray(event_timestamps, dtype=np.float64)[ord_t]
    ws = np.ones(len(idxs), dtype=np.float64) if event_weights is None else np.asarray(event_weights, dtype=np.float64)[ord_t]
    T = len(idxs)
    if T == 0:
        return idxs, ws, 0.0

    X = E[idxs]
    X_norm = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    # 1. Smooth time-decay factor relative to cutoff_ts (or ts[-1])
    ref_ts = float(cutoff_ts) if (cutoff_ts is not None and cutoff_ts >= ts[-1]) else float(ts[-1])
    ln2_hl = math.log(2.0) / max(float(half_life_days), 1e-3)
    age_days = np.maximum(0.0, (ref_ts - ts) / 86400.0)
    log_time_decay = -ln2_hl * age_days

    # 2. Window-level (session/regime) selective forgetting (`window_size` plays per window!)
    W_sz = max(int(window_size), 1)
    n_win = (T + W_sz - 1) // W_sz
    win_step_log = np.zeros(n_win, dtype=np.float64)
    mu_prev: np.ndarray | None = None
    for wi in range(n_win):
        s0, s1 = wi * W_sz, min(T, (wi + 1) * W_sz)
        w_vec = (ws[s0:s1, None] * X_norm[s0:s1]).sum(axis=0)
        wn = float(np.linalg.norm(w_vec))
        if wn > 1e-8:
            w_vec /= wn
        if mu_prev is not None and wn > 1e-8:
            cos_w = float(np.dot(w_vec, mu_prev))
            if cos_w < float(shift_cos_thresh):
                win_step_log[wi] = -float(shift_forget_gamma) * (float(shift_cos_thresh) - cos_w)
            mu_prev = (1.0 - float(ema_beta)) * mu_prev + float(ema_beta) * w_vec
            mn = float(np.linalg.norm(mu_prev))
            if mn > 1e-8:
                mu_prev /= mn
        elif wn > 1e-8:
            mu_prev = w_vec

    # Suffix sum of window shift penalties so events before a genuine regime shift are downweighted
    win_cum_log = np.zeros(n_win, dtype=np.float64)
    if n_win > 1:
        win_cum_log[:-1] = np.cumsum(win_step_log[1:][::-1])[::-1]
    ev_shift_log = np.repeat(win_cum_log, W_sz)[:T]

    kra_decay = np.exp(np.clip(log_time_decay + ev_shift_log, -25.0, 0.0))
    # Mix with long-term static anchor floor so core artist taste is preserved alongside recent shifts!
    fl = float(np.clip(static_floor, 0.0, 1.0))
    ret_w = (1.0 - fl) * kra_decay + fl * 1.0
    eff_w = ws * ret_w
    w_sum = float(eff_w.sum())
    if w_sum <= 1e-12:
        return idxs, np.zeros(T, dtype=np.float64), 0.0
    eff_n = (w_sum * w_sum) / max(float(np.sum(eff_w * eff_w)), 1e-12)
    return idxs, eff_w, float(eff_n)


def solve_kra_temporal_ridge(
    emb: np.ndarray,
    event_indices: np.ndarray,
    event_timestamps: np.ndarray,
    *,
    event_weights: np.ndarray | None = None,
    prec_mat: np.ndarray | None = None,
    eb_mix: float = 0.45,
    lam: float = 10.0,
    bg_gram: np.ndarray | None = None,
    bg: float = 3.0,
    half_life_days: float = 45.0,
    shift_forget_gamma: float = 0.35,
    window_size: int = 20,
    shift_cos_thresh: float = 0.25,
    ema_beta: float = 0.25,
    static_floor: float = 0.15,
    cutoff_ts: float | None = None,
) -> np.ndarray:
    """Closed-form `Kernel Ridge Attention (KRA)` recursive selective-forgetting Ridge (`2611.23896`).

    Fixes `W2A-BUG-2`:
      1. Scales `bg_gram` by `eff_n_scale = max(eff_n, 4.0)` matching `unified_v3.py`.
      2. Triggers `shift_forget_gamma` strictly on 20-track session/window regime shifts with
         a `static_floor` long-term anchor so `half_life_days` stays active and `eff_n` never collapses.
    """
    E = np.asarray(emb, dtype=np.float64)
    N, D = E.shape
    if len(event_indices) == 0:
        return np.zeros(D, dtype=np.float32)

    idxs, eff_w_raw, eff_n = compute_kra_event_weights(
        E, event_indices, event_timestamps,
        event_weights=event_weights, half_life_days=half_life_days,
        shift_forget_gamma=shift_forget_gamma, window_size=window_size,
        shift_cos_thresh=shift_cos_thresh, ema_beta=ema_beta,
        static_floor=static_floor, cutoff_ts=cutoff_ts,
    )
    w_sum = float(eff_w_raw.sum())
    if w_sum <= 1e-12:
        return np.zeros(D, dtype=np.float32)
    eff_n_scale = max(float(eff_n), 4.0)
    eff_w = eff_w_raw * (eff_n_scale / w_sum)

    X = E[idxs]
    A = (X * eff_w[:, None]).T @ X
    # Exact match to unified_v3: background Gram scales with effective sample count `eff_n_scale`!
    if bg_gram is not None:
        A = A + float(bg) * eff_n_scale * np.asarray(bg_gram, dtype=np.float64)
    else:
        A = A + float(bg) * eff_n_scale * (E.T @ E) / float(max(N, 1))

    if prec_mat is not None:
        P = np.asarray(prec_mat, dtype=np.float64)
        reg = float(lam) * ((1.0 - float(eb_mix)) * np.eye(D) + float(eb_mix) * P)
    else:
        reg = float(lam) * np.eye(D)
    A = A + reg
    b = (eff_w[:, None] * X).sum(axis=0)
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, b, rcond=None)[0]
    return w.astype(np.float32)


class GemiRecDictionary:
    """Catalog-level spherical Interest Dictionary (`GemiRec`, `A18`) for multi-genre secondary modes.

    Fits `K=32` catalog spherical centroids once (zero per-user k-means variance!), activates
    clusters where a user has `>= min_plays` and tight intra-cluster coherence `> coh_thresh`,
    and adds a coherence-gated residual boost for minority user modes.
    """

    def __init__(self, centroids: np.ndarray):
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)  # (K, D)

    @classmethod
    def fit(cls, emb: np.ndarray, *, n_clusters: int = 32, n_iters: int = 12, seed: int = 7) -> "GemiRecDictionary":
        E = np.asarray(emb, dtype=np.float32)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        N, D = E.shape
        K = min(int(n_clusters), max(2, N // 20))
        rng = np.random.default_rng(seed)
        c_idx = rng.choice(N, size=K, replace=False)
        C = E[c_idx].copy()
        for _ in range(int(n_iters)):
            asgn = np.argmax(E @ C.T, axis=1)
            for k in range(K):
                m = asgn == k
                if np.any(m):
                    v = E[m].mean(axis=0)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-8:
                        C[k] = v / vn
        return cls(C)

    def score_secondary_modes(
        self,
        emb: np.ndarray,
        user_items: list[tuple[np.ndarray, np.ndarray]],
        *,
        min_plays: int = 4,
        coh_thresh: float = 0.45,
        max_modes: int = 4,
    ) -> np.ndarray:
        """Return `(U, N)` coherence-gated multi-interest max-mode affinity scores."""
        E = np.asarray(emb, dtype=np.float32)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        U = len(user_items)
        N = E.shape[0]
        out = np.zeros((U, N), dtype=np.float32)
        cat_asgn = np.argmax(E @ self.centroids.T, axis=1)
        for u, (idxs, w) in enumerate(user_items):
            if len(idxs) < min_plays * 2:
                continue
            Xu = E[idxs]
            wu = np.asarray(w, dtype=np.float32)
            asgn_u = cat_asgn[idxs]
            mode_vecs: list[np.ndarray] = []
            mode_str: list[float] = []
            for k in np.unique(asgn_u):
                m = asgn_u == k
                if int(m.sum()) < min_plays:
                    continue
                Xk = Xu[m]
                wk = wu[m]
                vk = (wk[:, None] * Xk).sum(axis=0)
                vn = float(np.linalg.norm(vk))
                if vn < 1e-8:
                    continue
                vk /= vn
                coh = float(np.mean(Xk @ vk))
                if coh >= coh_thresh:
                    mode_vecs.append(vk.astype(np.float32))
                    mode_str.append(coh * math.log1p(float(wk.sum())))
            if len(mode_vecs) < 2:
                continue
            ord_m = np.argsort(-np.asarray(mode_str))[:max_modes]
            M_mat = np.stack([mode_vecs[i] for i in ord_m], axis=0)  # (M_act, D)
            sims = E @ M_mat.T  # (N, M_act)
            out[u] = sims.max(axis=1)
        return out
