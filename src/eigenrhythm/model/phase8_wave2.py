"""Phase 8 Wave 2A Verified Promoted Winners (`A11`, `A10`, `A50`, `A18`).

Contains only the promoted, zero-leakage, CPU-inference-compatible Wave-2A winners and the
shared Stage-2 trainer/predictor:
  - `A11` (`STRMStage2Ranker`): Weight-tied looped/recursive Stage-2 ranker (`T=2`:
    `STRM-Set-T2` with sparse same-artist pooling on `bench_p6`, `STRM-Pointwise-T2` on `ug1k`).
  - `A10` (`MiniWHALERanker`, `MiniTastePFNRanker`, `build_pair_sims_coord_free`):
    `Wukong+HSTU` factorized interaction ranker and coordinate-free pairwise history-candidate
    cross-attention ranker (`pair_sims[..., 0]` masked under CF-dropout).
  - `A50` (`DealRank16x32Ranker`): `16x32` parallel listwise cross-candidate attention ranker.
  - `A18` (`compute_kra_event_weights`, `solve_kra_temporal_ridge`): Kernel Ridge Attention
    temporal selective-forgetting decay strictly for personal `chrono/new` taste drift.
"""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.model.phase8_wave1 import WAVE1_CF_FEATURE_INDICES

log = logging.getLogger(__name__)

_CF_PROXY_FEATURE_NAMES: frozenset[str] = frozenset({
    "stage1_rank_pct",
    "stage1_gap_top1",
    "ridge_view_std",
    "post_sigma_z",
    "post_t_stat_z",
    "within_art_rank_inv",
    "art_within_rank",
    "art_score_vs_best",
})


def infer_cf_feature_indices(feature_names: tuple[str, ...] | list[str]) -> tuple[int, ...]:
    """Dynamically resolve CF-dependent feature column indices by name (works across Wave-1 & SetRank schemas)."""
    out: list[int] = []
    for idx, raw_name in enumerate(feature_names):
        name = str(raw_name).strip().lower()
        tokens = name.split("_")
        if ("cf" in tokens) or (name in _CF_PROXY_FEATURE_NAMES):
            out.append(idx)
    return tuple(out)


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
    """Vectorized GPU-friendly within-user ListNet + Cap-Feasible `cap=2` LambdaRank + `Mult-IPS`."""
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

    logits_np = logits_m.detach().cpu().numpy()
    y_np = y_eff.detach().cpu().numpy()
    arts_np = cand_arts.detach().cpu().numpy() if cand_arts is not None else None
    vm_np = valid_mask.detach().cpu().numpy() if valid_mask is not None else None

    eff_disc_np = np.zeros((B, K), dtype=np.float32)
    is_capped_np = np.zeros((B, K), dtype=bool)
    y_listnet_np = y_np.copy()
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
                else:
                    is_capped_np[b, p] = True

            # Cap-feasible ideal target distribution: only top-`cap` positives per artist
            # (ordered by relevance descending, then current logit descending) earn cap-feasible DCG.
            pos_idxs = np.flatnonzero(yb_np > 0.0)
            if len(pos_idxs) > 0:
                art_pos: dict[int, list[int]] = {}
                for p in pos_idxs:
                    if vm_np is not None and not vm_np[b, p]:
                        continue
                    art_pos.setdefault(int(arts_np[b, p]), []).append(int(p))
                for p_list in art_pos.values():
                    if len(p_list) > cap:
                        p_list.sort(key=lambda idx: (float(yb_np[idx]), float(logits_np[b, idx])), reverse=True)
                        for extra_p in p_list[cap:]:
                            y_listnet_np[b, extra_p] = 0.0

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

    y_ln_t = torch.from_numpy(y_listnet_np).to(device)
    has_ln = y_ln_t.sum(dim=1) > 0.0
    if has_ln.any():
        y_hp = y_ln_t[has_ln]
        l_hp = logits_m[has_ln]
        p_tgt = y_hp / y_hp.sum(dim=1, keepdim=True).clamp(min=1e-6)
        loss_listnet = -(p_tgt * F.log_softmax(l_hp / float(temp), dim=-1)).sum(dim=-1).mean()
    else:
        loss_listnet = logits.sum() * 0.0

    if lambdarank_weight <= 0.0 or not valid_b_list:
        return float(listnet_weight) * loss_listnet

    disc_t = torch.from_numpy(eff_disc_np).to(device)
    capped_t = torch.from_numpy(is_capped_np).to(device)
    idcg_t = torch.from_numpy(idcg_np).to(device)

    vb = torch.tensor(valid_b_list, dtype=torch.long, device=device)
    y_v = y_eff[vb]
    l_v = logits_m[vb]
    d_v = disc_t[vb]
    c_v = capped_t[vb]
    a_v = cand_arts[vb] if cand_arts is not None else None
    idcg_v = idcg_t[vb].unsqueeze(1).unsqueeze(2)
    vm_v = valid_mask[vb] if valid_mask is not None else None

    pos_counts = (y_v > 0.0).sum(dim=1)
    max_p = int(pos_counts.max().item())
    y_pos, pos_idx = torch.topk(y_v, k=max_p, dim=1, largest=True, sorted=False)
    l_pos = torch.gather(l_v, 1, pos_idx)
    d_pos = torch.gather(d_v, 1, pos_idx)
    c_pos = torch.gather(c_v, 1, pos_idx)

    pair_m = (y_pos.unsqueeze(2) > y_v.unsqueeze(1)) & (y_pos.unsqueeze(2) > 0.0)
    if vm_v is not None:
        pair_m = pair_m & vm_v.unsqueeze(1)

    diff = l_pos.unsqueeze(2) - l_v.unsqueeze(1)
    delta_g = (y_pos.unsqueeze(2) - y_v.unsqueeze(1)).abs()
    delta_d = (d_pos.unsqueeze(2) - d_v.unsqueeze(1)).abs()
    # Prevent gradient inversion on capped-out 3rd+ positives (`d1a72697` Bug 2):
    # a capped-out positive (`c_pos=True`) has `d_pos=0.0`, which previously inflated
    # `delta_d = |0 - d_v| = 1.0` against negatives (3.28x stronger upward push fighting `cap=2`).
    # Keep swaps ONLY against lower-relevance same-artist tracks (where swapping improves the
    # artist's top-`cap` picks) and zero cross-artist pair weights for capped-out positives.
    if cap > 0 and a_v is not None:
        a_pos = torch.gather(a_v, 1, pos_idx)
        same_art_pair = a_pos.unsqueeze(2) == a_v.unsqueeze(1)
        cross_art_capped = c_pos.unsqueeze(2) & (~same_art_pair)
        pair_m = pair_m & (~cross_art_capped)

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
    seed: int = 42,
) -> float:
    """Fast validation NDCG@20 over Stage-2 `(U, K)` candidate matrices with deterministic tie-breaking (Audit2 P1-4)."""
    U, K = preds.shape
    inv_log2 = 1.0 / np.log2(np.arange(20, dtype=np.float64) + 2.0)
    rng = np.random.default_rng(int(seed))
    nds: list[float] = []
    for u in range(U):
        yu = y_val[u]
        if not np.any(yu > 0.0):
            continue
        # Deterministic random tie-breaking prevents collapsed constant rankers from inheriting Stage-1 order!
        order = np.lexsort((rng.random(K), -preds[u]))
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


def build_phase8_wave2_param_groups(
    model: nn.Module,
    *,
    weight_decay: float,
) -> list[dict]:
    """Partition Phase-8 Wave-2 ranker params into decay vs no-decay (excluding 1D norms/biases/gates/embeddings)."""
    no_decay_tokens = ("bias", "norm", "ln_", "stage1_skip", "ema_logits", "step_emb", "emb")
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim < 2 or any(tok in lname for tok in no_decay_tokens):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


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
    """Unified GPU/CPU Stage-2 trainer supporting arbitrary ranker architectures & CF-dropout."""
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

    U_ok, _, F_dim = X_np.shape
    model = model.to(dev)
    if U_ok == 0:
        model.eval()
        return model.cpu(), {"n_train_users": 0, "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}

    valid_cf_idx = [i for i in cf_feature_indices if 0 <= i < F_dim]
    opt = torch.optim.AdamW(
        build_phase8_wave2_param_groups(model, weight_decay=weight_decay),
        lr=lr,
    )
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
                    cf_idx_t = torch.tensor(valid_cf_idx, dtype=torch.long, device=dev)
                    keep_u = (~drop_u).view(-1, 1, 1).to(xb.dtype)
                    xb[:, :, cf_idx_t] = xb[:, :, cf_idx_t] * keep_u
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
                # Correlate reranker `logits` directly with pure-audio `pab` (using `l_z - xb[:, :, 0]`
                # is algebraically `<= 0` whenever `xb[:, :, 0] == pab` with singular gradient as rho->1).
                l_c = logits - logits.mean(dim=1, keepdim=True)
                a_c = pab - pab.mean(dim=1, keepdim=True)
                denom = torch.sqrt((l_c * l_c).sum(dim=1) * (a_c * a_c).sum(dim=1) + 1e-5)
                corr_b = (l_c * a_c).sum(dim=1) / denom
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

    if best_ep > 0:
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
# 2. A11: STRM Looped / Recursive Stage-2 Ranker (`STRM-Set-T2`, `STRM-Pointwise-T2`)
# ---------------------------------------------------------------------------


def _sparse_artist_group_mean_max(h: torch.Tensor, cand_arts: torch.Tensor | None) -> torch.Tensor:
    """Fast O(B*K) same-artist group-mean context pooling."""
    B, K, _ = h.shape
    if cand_arts is None:
        return torch.zeros_like(h)
    valid = cand_arts >= 0
    same = (cand_arts.unsqueeze(2) == cand_arts.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    eye = torch.eye(K, dtype=torch.bool, device=h.device).unsqueeze(0)
    peers = same & (~eye)
    cnt = peers.float().sum(dim=-1, keepdim=True)
    peer_mean = torch.bmm(peers.float(), h) / cnt.clamp(min=1.0)
    return torch.where(cnt > 0.0, peer_mean, torch.zeros_like(h))


class STRMStage2Ranker(nn.Module):
    """Looped weight-tied recursive Stage-2 Ranker (`STRM`, `arXiv:2611.23677`, promoted `T=2`).

    Runs `n_steps` recursive refinement iterations using a single shared residual block,
    learned step embeddings, and EMA state damping `h_{t+1} = (1-a)*h_t + a*(h0 + f(...))`.
    Set `use_set_context=True` for `STRM-Set-T2` (`bench_p6`) or `False` for `STRM-Pointwise-T2` (`ug1k`).
    """

    accepts_extra_kwargs = True

    def __init__(
        self,
        in_dim: int,
        *,
        d_model: int = 32,
        n_steps: int = 2,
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
        h0 = self.in_proj(x)
        h = h0
        for t in range(self.n_steps):
            ht = h + self.step_emb[t].view(1, 1, -1)
            if self.use_set_context:
                cur_sc = self.stage1_skip * x[:, :, self.stage1_col_idx] + 0.5 * self.out_head(ht).squeeze(-1)
                if cand_arts is not None:
                    valid_m = cand_arts >= 0
                    cur_sc = cur_sc.masked_fill(~valid_m, -1e4)
                    w_top = F.softmax(cur_sc * 1.5, dim=-1) * valid_m.float()
                    w_top = (w_top / w_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)).unsqueeze(-1)
                else:
                    w_top = F.softmax(cur_sc * 1.5, dim=-1).unsqueeze(-1)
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
# 3. A10: Mini-TastePFN (Coordinate-Free Cross-Attention) & Mini-WHALE
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_pair_sims_coord_free(
    cands: np.ndarray,
    h_idx: np.ndarray,
    h_w: np.ndarray,
    h_mask: np.ndarray,
    embs_dict: dict[str, np.ndarray],
    *,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Compute coordinate-free `(U, K, L_h, 5)` candidate-to-history multi-stream cosines."""
    dev = torch.device(device)
    U, K = cands.shape
    L_h = h_idx.shape[1]
    out = np.zeros((U, K, L_h, 5), dtype=np.float16)
    streams = [torch.from_numpy(embs_dict[k]).to(dev) for k in ("cf", "mu", "c2", "mert")]

    for i0 in range(0, U, 128):
        i1 = min(U, i0 + 128)
        cb = torch.from_numpy(cands[i0:i1].astype(np.int64)).to(dev)
        hb = torch.from_numpy(h_idx[i0:i1].astype(np.int64)).to(dev)
        # Audit2 P1-4: train_items weights `h_w` are already `log1p(plays)`; avoid double `log1p`!
        wb = torch.from_numpy(np.asarray(h_w[i0:i1], dtype=np.float32)).to(dev)
        mb = torch.from_numpy(h_mask[i0:i1]).to(dev)
        B = cb.shape[0]
        s_list = []
        for E in streams:
            sim = torch.bmm(E[cb], E[hb].transpose(1, 2)) * mb.unsqueeze(1).float()
            s_list.append(sim)
        s_list.append(wb.unsqueeze(1).expand(B, K, L_h) * mb.unsqueeze(1).float())
        out[i0:i1] = torch.stack(s_list, dim=-1).half().cpu().numpy()
    return out


class _TallSkinnyLinearFn(torch.autograd.Function):
    """Exact fp32 linear avoiding rocBLAS gfx1151 ~15x slowdown on tall-skinny `dW = go.T @ x`."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        out = x2 @ weight.T
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(x2, weight)
        ctx.has_bias = bias is not None
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x2, weight = ctx.saved_tensors
        go2 = grad_output.reshape(-1, weight.shape[0])
        dx = (go2 @ weight).reshape(*grad_output.shape[:-1], weight.shape[1]) if ctx.needs_input_grad[0] else None
        dw: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            m, k_in = x2.shape
            n_out = weight.shape[0]
            # Split M into chunks of <= 65536 rows so rocBLAS runs batched GEMM instead of slow tall-skinny dW.
            chunk = 65536
            n_full = m // chunk
            if n_full > 0:
                m_full = n_full * chunk
                go_c = go2[:m_full].reshape(n_full, chunk, n_out)
                x_c = x2[:m_full].reshape(n_full, chunk, k_in)
                dw = torch.bmm(go_c.transpose(1, 2), x_c).sum(dim=0)
                if m_full < m:
                    dw = dw + go2[m_full:].T @ x2[m_full:]
            else:
                dw = go2.T @ x2
        db = go2.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, dw, db


def _fast_linear(x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
    """Use chunked-bmm backward for tall-skinny CUDA/ROCm fp32 linears (exact math, 15x faster on gfx1151)."""
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and lin.weight.dtype == torch.float32
        and (x.numel() // max(x.shape[-1], 1)) >= 65536
        and max(lin.in_features, lin.out_features) <= 64
    ):
        return _TallSkinnyLinearFn.apply(x, lin.weight, lin.bias)
    return F.linear(x, lin.weight, lin.bias)


class MiniTastePFNRanker(nn.Module):
    """Coordinate-free factorized in-context cross-attention ranker (`Mini-TastePFN`, `A10`).

    Candidate tokens cross-attend over `L_h <= 32` history plays using ONLY coordinate-free
    pairwise candidate-to-history multi-stream similarities `(B, K, L_h, pair_dim)`.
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

        self.pair_enc = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cand_q = nn.Linear(in_dim, d_model)
        self.attn_score = nn.Linear(d_model, n_heads)
        self.val_proj = nn.Linear(d_model, d_model)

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
            L_h = pair_sims.shape[2]
            ps_f = pair_sims.float()
            h_lin = _fast_linear(ps_f, self.pair_enc[0])
            hp = self.pair_enc[2](self.pair_enc[1](h_lin))
            cq = self.cand_q(x).unsqueeze(2)
            att_logits = _fast_linear(torch.tanh(hp + cq), self.attn_score)
            if u_hist_mask is not None:
                att_logits = att_logits.masked_fill(~u_hist_mask.view(B, 1, L_h, 1), -1e4)
            w = F.softmax(att_logits, dim=2)
            v = _fast_linear(hp, self.val_proj).view(B, K, L_h, self.n_heads, self.d_model // self.n_heads)
            ctx = (w.unsqueeze(-1) * v).sum(dim=2).reshape(B, K, self.d_model)
            # Audit2 P1-4: Zero out ctx strictly on rows where u_hist_mask is all-False (no softmax(-1e4) bias leak!)
            if u_hist_mask is not None:
                has_hist = u_hist_mask.any(dim=1).to(dtype=ctx.dtype).view(B, 1, 1)
                ctx = ctx * has_hist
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
        self.lcb = nn.Linear(in_dim, d_emb)
        self.fm_u = nn.Linear(in_dim, n_fm, bias=False)
        self.fm_v = nn.Linear(in_dim, n_fm, bias=False)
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
        h_fm = self.fm_u(xn) * self.fm_v(xn)
        h_cat = torch.cat([h_lin, h_fm], dim=-1)
        h_gate = self.drop(F.silu(self.hstu_u(h_cat)) * self.hstu_v(h_cat))
        return (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.out_head(h_gate).squeeze(-1)
        )


# ---------------------------------------------------------------------------
# 4. A50: DealRank 16x32 Parallel Listwise Reranker
# ---------------------------------------------------------------------------


class DealRank16x32Ranker(nn.Module):
    """`DealRank` `16x32` parallel listwise cross-candidate reranker (`arXiv:2611.22392`).

    Stratifies Top-K candidates (`K <= 512`) into `16` interleaved buckets of `32` candidates,
    runs 1-layer multi-head self-attention inside every bucket in parallel, then runs one
    championship round on the top-2 winners from each bucket.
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
        B, K, _ = x.shape
        NB, BS = self.n_buckets, self.bucket_size
        K_pad = NB * BS
        cand_arts = kwargs.get("cand_arts")
        if cand_arts is not None:
            valid_k = (cand_arts.to(device=x.device) >= 0)
        else:
            valid_k = torch.ones(B, K, dtype=torch.bool, device=x.device)

        h = self.in_proj(x) * valid_k.unsqueeze(-1).to(dtype=x.dtype)
        if K < K_pad:
            pad_len = K_pad - K
            h_pad = F.pad(h, (0, 0, 0, pad_len))
            valid_pad = torch.cat([
                valid_k,
                torch.zeros(B, pad_len, dtype=torch.bool, device=x.device),
            ], dim=1)
        else:
            h_pad = h[:, :K_pad]
            valid_pad = valid_k[:, :K_pad]

        h_deal = h_pad.view(B, BS, NB, self.d_model).transpose(1, 2).reshape(B * NB, BS, self.d_model)
        v_deal = valid_pad.view(B, BS, NB).transpose(1, 2).reshape(B * NB, BS)
        # Guard all-False buckets against NaN in MultiheadAttention
        bucket_has_any = v_deal.any(dim=1)
        v_deal_safe = v_deal.clone()
        if not bool(bucket_has_any.all().item()):
            v_deal_safe[~bucket_has_any, 0] = True

        attn_out, _ = self.bucket_attn(h_deal, h_deal, h_deal, key_padding_mask=~v_deal_safe, need_weights=False)
        attn_out = attn_out * v_deal.unsqueeze(-1).to(dtype=attn_out.dtype)
        hb = self.b_ln1(h_deal + attn_out)
        hb = self.b_ln2(hb + self.b_ffn(hb))

        h_un = hb.view(B, NB, BS, self.d_model).transpose(1, 2).reshape(B, K_pad, self.d_model)[:, :K]
        base_logits = (
            self.stage1_skip * x[:, :, self.stage1_col_idx]
            + self.lin(x).squeeze(-1)
            + 0.5 * self.bucket_head(h_un).squeeze(-1)
        )

        k_fin = min(2, BS)
        masked_base = base_logits.masked_fill(~valid_k, -1e4)
        b_scores = F.pad(masked_base, (0, max(0, K_pad - K)), value=-1e4)[:, :K_pad]
        b_scores = b_scores.view(B, BS, NB).transpose(1, 2)
        _, top_slot = torch.topk(b_scores, k=k_fin, dim=-1)
        b_ids = torch.arange(NB, device=x.device).view(1, NB, 1)
        raw_fin_pos = (top_slot * NB + b_ids).reshape(B, NB * k_fin)
        fin_pos = raw_fin_pos.clamp(max=K - 1)
        valid_fin = (raw_fin_pos < K) & torch.gather(valid_k, 1, fin_pos)
        fin_has_any = valid_fin.any(dim=1)
        valid_fin_safe = valid_fin.clone()
        if not bool(fin_has_any.all().item()):
            valid_fin_safe[~fin_has_any, 0] = True

        h_fin = torch.gather(h_un, 1, fin_pos.unsqueeze(-1).expand(-1, -1, self.d_model))
        c_out, _ = self.champ_attn(h_fin, h_fin, h_fin, key_padding_mask=~valid_fin_safe, need_weights=False)
        c_h = self.c_ln(h_fin + c_out)
        c_delta = 0.25 * self.champ_head(c_h).squeeze(-1) * valid_fin.float()

        final_logits = base_logits.clone()
        final_logits.scatter_add_(1, fin_pos, c_delta)
        return final_logits


# ---------------------------------------------------------------------------
# 5. A18: Kernel Ridge Attention (KRA) Temporal Selective-Forgetting Drift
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

    Applies `shift_forget_gamma` strictly on 20-track rolling session windows when
    `cos < shift_cos_thresh` and retains a `static_floor` long-term anchor so `half_life_days`
    remains active and `eff_n` never collapses. Returns `(sorted_indices, eff_weights, eff_n)`.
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

    ref_ts = float(cutoff_ts) if (cutoff_ts is not None and cutoff_ts >= ts[-1]) else float(ts[-1])
    ln2_hl = math.log(2.0) / max(float(half_life_days), 1e-3)
    age_days = np.maximum(0.0, (ref_ts - ts) / 86400.0)
    log_time_decay = -ln2_hl * age_days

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

    win_cum_log = np.zeros(n_win, dtype=np.float64)
    if n_win > 1:
        win_cum_log[:-1] = np.cumsum(win_step_log[1:][::-1])[::-1]
    ev_shift_log = np.repeat(win_cum_log, W_sz)[:T]

    kra_decay = np.exp(np.clip(log_time_decay + ev_shift_log, -25.0, 0.0))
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
    """Closed-form `Kernel Ridge Attention (KRA)` recursive selective-forgetting Ridge (`2611.23896`)."""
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
