"""Continuous-Token Causal Session Transformer (HSTU-style, Stage 5C / Ablation 3).

Models chronological listening sequences purely over continuous audio+stem/taste embeddings +
time-delta + repeat/skip/completion features (zero item-ID memorization, so it generalizes
seamlessly to brand-new tracks and unheard discovery candidates).

Outputs:
  - `query`: L2-normalized dynamic current-session mood query in taste-audio space
  - `confidence`: learned scalar in (0, 1) reflecting in-session recency & coherence

Evaluation protocol (100% leak-free chronological):
  - Strictly `< cutoff` transitions train the session encoder.
  - Strictly `>= cutoff` transitions evaluate next-track / next-session Hit@20 & NDCG@20
    comparing `static` global ranker vs `session` only vs `blended` (`static + alpha * session`),
    both overall and strictly excluding immediate self-repeats (`next != prev`).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.model.data import EmbeddingStore, Universe

log = logging.getLogger(__name__)

CTX_DIM = 5  # [log_dt_prev, log_dt_query, in_session, log_prev_plays, completion_or_skip]


class HSTUBlock(nn.Module):
    """HSTU-style gated causal self-attention block with relative time-delta bias."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        # HSTU splits projection into U (gate), Q, K, V
        self.uqkv = nn.Linear(d_model, d_model * 4, bias=False)
        self.rel_time_mlp = nn.Sequential(
            nn.Linear(1, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, rel_dt: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D)
        pad_mask: (B, L) bool (True = valid token, False = padding)
        rel_dt: (B, L, L) float32 log1p(|t_i - t_j|) / 10.0
        """
        B, L, D = x.shape
        h = self.norm1(x)
        u, q, k, v = self.uqkv(h).chunk(4, dim=-1)
        u = F.silu(u)
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, L, dh)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, L, L)
        tb = self.rel_time_mlp(rel_dt.unsqueeze(-1)).permute(0, 3, 1, 2)        # (B, H, L, L)
        scores = scores + tb

        # Strict causal mask + key padding mask
        causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=x.device))
        valid_k = pad_mask.unsqueeze(1).unsqueeze(2)                             # (B, 1, 1, L)
        allowed = causal.unsqueeze(0).unsqueeze(0) & valid_k
        # Keep diagonal allowed for all rows so padded rows never produce NaN in softmax
        diag = torch.eye(L, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(~(allowed | diag), -1e4)

        # HSTU pointwise SiLU attention normalized by valid key count (smoother than softmax for recs)
        att = F.silu(scores) * allowed.float()
        denom = allowed.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        att = self.drop(att / denom)

        ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.out_proj(u * ctx))
        x = x + self.ffn(self.norm2(x))
        return x * pad_mask.unsqueeze(-1).float()


class CausalSessionTransformer(nn.Module):
    """Tiny HSTU-style continuous-token causal sequence encoder (1-2 layers, d=128, zero item IDs)."""

    def __init__(
        self,
        item_dim: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 12,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.item_dim = item_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_len = max_len

        self.item_in = nn.Sequential(
            nn.LayerNorm(item_dim),
            nn.Dropout(dropout),
            nn.Linear(item_dim, d_model),
        )
        self.ctx_in = nn.Sequential(
            nn.Linear(CTX_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([HSTUBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.query_head = nn.Linear(d_model, item_dim)
        self.conf_head = nn.Sequential(nn.Linear(d_model, 32), nn.SiLU(), nn.Linear(32, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(
        self,
        seq_vecs: torch.Tensor,
        ctx_feats: torch.Tensor,
        pad_mask: torch.Tensor,
        timestamps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            seq_vecs: (B, L, item_dim) continuous audio/taste tokens (right-aligned or left-aligned)
            ctx_feats: (B, L, CTX_DIM) continuous time/repeat/skip context
            pad_mask: (B, L) bool (True = real event)
            timestamps: optional (B, L) float seconds for relative time bias

        Returns:
            query: (B, item_dim) L2-normalized dynamic session mood vector
            confidence: (B,) scalar in (0, 1)
        """
        B, L, _ = seq_vecs.shape
        pos = self.pos_emb[:L].unsqueeze(0)
        h = (self.item_in(seq_vecs.float()) + self.ctx_in(ctx_feats.float()) + pos) * pad_mask.unsqueeze(-1).float()

        if timestamps is not None:
            dt = (timestamps.unsqueeze(2) - timestamps.unsqueeze(1)).abs().clamp(max=1e7)
            rel_dt = torch.log1p(dt) / 10.0
        else:
            rel_dt = torch.zeros((B, L, L), device=seq_vecs.device, dtype=torch.float32)

        for blk in self.blocks:
            h = blk(h, pad_mask, rel_dt)

        # Pick the last valid position per sequence (works for both left-aligned and right-aligned masks)
        pos_idx = torch.arange(L, device=h.device).unsqueeze(0)
        lengths = (pos_idx * pad_mask.long()).max(dim=1).values
        last_h = h[torch.arange(B, device=h.device), lengths]
        last_h = self.out_norm(last_h)

        # Residual blend with last played track vector stabilizes cold-start / short-context queries
        last_v = seq_vecs[torch.arange(B, device=h.device), lengths].float()
        q = F.normalize(self.query_head(last_h) + 0.35 * F.normalize(last_v, dim=-1), dim=-1)
        conf = torch.sigmoid(self.conf_head(last_h).squeeze(-1))
        return q, conf


@dataclass
class SessionSample:
    hist_idx: np.ndarray      # (L,) int64 indices into catalog keys
    ctx: np.ndarray           # (L, CTX_DIM) float32
    mask: np.ndarray          # (L,) bool
    ts: np.ndarray            # (L,) float32 relative timestamps (seconds from first event in window)
    target_idx: int           # int index into catalog keys
    target_ts: int
    prev_idx: int
    in_session: bool          # True if dt(prev -> target) <= session_gap_s


def build_chronological_sequences(
    uni: Universe,
    key_to_idx: dict[str, int],
    *,
    cutoff: int,
    max_len: int = 12,
    session_gap_s: int = 1800,
    min_history: int = 2,
    skip_events: dict[tuple[int, str], bool] | None = None,
) -> tuple[list[SessionSample], list[SessionSample]]:
    """Build strictly leak-free chronological (train < cutoff, test >= cutoff) next-track samples.

    Every event is a matched play `(ts, key)` present in `key_to_idx`. Test transitions ONLY see
    play events strictly before `target_ts` (causal) and never leak future repeats/counts.
    """
    events: list[tuple[int, int, str]] = []
    for ts, k in uni.all_plays:
        if k is not None and k in key_to_idx:
            events.append((int(ts), key_to_idx[k], k))
    events.sort(key=lambda x: x[0])

    train_s: list[SessionSample] = []
    test_s: list[SessionSample] = []
    seen_counts: dict[int, int] = {}
    skip_map = skip_events or {}

    hist_idx_buf: list[int] = []
    hist_ts_buf: list[int] = []
    hist_rep_buf: list[float] = []
    hist_sk_buf: list[float] = []

    for ts, idx, key in events:
        if len(hist_idx_buf) >= min_history:
            w_idx = hist_idx_buf[-max_len:]
            w_ts = hist_ts_buf[-max_len:]
            w_rep = hist_rep_buf[-max_len:]
            w_sk = hist_sk_buf[-max_len:]
            L = len(w_idx)

            arr_idx = np.zeros(max_len, dtype=np.int64)
            arr_ctx = np.zeros((max_len, CTX_DIM), dtype=np.float32)
            arr_mask = np.zeros(max_len, dtype=bool)
            arr_ts = np.zeros(max_len, dtype=np.float32)

            t0 = w_ts[0]
            for j in range(L):
                arr_idx[j] = w_idx[j]
                arr_mask[j] = True
                arr_ts[j] = float(w_ts[j] - t0)
                dt_prev = float(max(0, w_ts[j] - w_ts[j - 1])) if j > 0 else float(session_gap_s)
                dt_q = float(max(0, ts - w_ts[j]))
                in_s = 1.0 if dt_prev <= session_gap_s else 0.0
                arr_ctx[j] = [
                    math.log1p(min(dt_prev, 1e6)) / 10.0,
                    math.log1p(min(dt_q, 1e6)) / 10.0,
                    in_s,
                    w_rep[j],
                    w_sk[j],
                ]

            dt_target = ts - w_ts[-1]
            sample = SessionSample(
                hist_idx=arr_idx,
                ctx=arr_ctx,
                mask=arr_mask,
                ts=arr_ts,
                target_idx=idx,
                target_ts=ts,
                prev_idx=w_idx[-1],
                in_session=(0 <= dt_target <= session_gap_s),
            )
            if ts < cutoff:
                train_s.append(sample)
            else:
                test_s.append(sample)

        prev_c = seen_counts.get(idx, 0)
        seen_counts[idx] = prev_c + 1
        hist_idx_buf.append(idx)
        hist_ts_buf.append(ts)
        hist_rep_buf.append(math.log1p(prev_c) / 3.0)
        hist_sk_buf.append(-1.0 if skip_map.get((ts, key), False) else 1.0)

    return train_s, test_s


def train_session_encoder(
    item_vecs: np.ndarray,
    train_samples: list[SessionSample],
    *,
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    max_len: int = 12,
    dropout: float = 0.35,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.08,
    device: str = "cpu",
    seed: int = 7,
    min_samples: int = 8,
) -> tuple[CausalSessionTransformer | None, dict]:
    """Train the tiny continuous-token HSTU causal session transformer strictly on pre-cutoff transitions."""
    if len(train_samples) < min_samples:
        log.warning("too few chronological transitions (%d) for session encoder", len(train_samples))
        return None, {"n_train": len(train_samples), "skipped": True}

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    V = torch.from_numpy(item_vecs.astype(np.float32))
    V = F.normalize(V, dim=-1)
    item_dim = int(V.shape[1])

    model = CausalSessionTransformer(
        item_dim=item_dim, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        max_len=max_len, dropout=dropout,
    ).to(device)

    # Pre-pack sample arrays for fast batching
    N = len(train_samples)
    h_idx = np.stack([s.hist_idx for s in train_samples])
    h_ctx = np.stack([s.ctx for s in train_samples])
    h_msk = np.stack([s.mask for s in train_samples])
    h_ts = np.stack([s.ts for s in train_samples])
    t_idx = np.array([s.target_idx for s in train_samples], dtype=np.int64)
    in_sess = np.array([s.in_session for s in train_samples], dtype=bool)
    # Upweight genuine in-session transitions (within session_gap_s) 2x over cross-day jumps
    sample_w = np.where(in_sess, 2.0, 0.7).astype(np.float64)
    sample_p = sample_w / sample_w.sum()

    B = min(batch_size, max(32, N // 4))
    steps_per_ep = max(8, min(140, N // B))
    total_steps = epochs * steps_per_ep
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.15)
    V_dev = V.to(device)

    model.train()
    last_loss = 0.0
    for _ in range(total_steps):
        sel = rng.choice(N, size=B, replace=N < B, p=sample_p)
        b_h = torch.from_numpy(h_idx[sel]).to(device)
        b_v = V_dev[b_h]                                        # (B, L, D)
        # Scale Gaussian jitter to unit-norm coordinate std (1 / sqrt(D)) so SNR <= 0.12 for all D
        eff_noise_std = 0.12 / math.sqrt(item_dim)
        b_v = F.normalize(b_v + eff_noise_std * torch.randn_like(b_v), dim=-1)
        b_ctx = torch.from_numpy(h_ctx[sel]).to(device)
        b_msk = torch.from_numpy(h_msk[sel]).to(device)
        b_ts = torch.from_numpy(h_ts[sel]).to(device)
        b_tgt_i = torch.from_numpy(t_idx[sel]).to(device)
        b_tgt_v = V_dev[b_tgt_i]                                # (B, D)

        q, conf = model(b_v, b_ctx, b_msk, b_ts)
        scale = model.logit_scale.exp().clamp(2.0, 30.0)
        # In-batch sampled-softmax InfoNCE (mask duplicate target collisions in batch)
        logits = (q @ b_tgt_v.T) * scale
        same_t = b_tgt_i[:, None] == b_tgt_i[None, :]
        same_t.fill_diagonal_(False)
        logits = logits.masked_fill(same_t, -1e9)
        tgt = torch.arange(B, device=device)
        loss_nce = F.cross_entropy(logits, tgt)

        # Confidence calibration: predict higher confidence on genuine in-session transitions
        y_conf = torch.from_numpy(in_sess[sel].astype(np.float32)).to(device)
        loss_conf = F.binary_cross_entropy(conf.clamp(1e-4, 1.0 - 1e-4), y_conf)

        loss = loss_nce + 0.15 * loss_conf
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    return model.cpu(), {
        "n_train": N,
        "n_in_session_train": int(in_sess.sum()),
        "final_loss": round(last_loss, 4),
    }


@torch.no_grad()
def eval_next_session(
    model: CausalSessionTransformer,
    item_vecs: np.ndarray,
    static_scores: np.ndarray,
    test_samples: list[SessionSample],
    *,
    pool_mask: np.ndarray | None = None,
    artist_of_idx: list[str] | None = None,
    cross_artist_only: bool = False,
    exp_gamma: float = 0.72,
    blend_alpha: float = 0.50,
    in_session_only: bool = True,
    exclude_self_repeat: bool = True,
    k: int = 20,
    max_eval: int = 2000,
    device: str = "cpu",
) -> dict:
    """Strictly chronological next-track / cross-artist session evaluation comparing:
      - `static`: global static taste ranker only
      - `exp_centroid`: zero-parameter exponential-decay session centroid + skip-subtraction baseline
      - `exp_blended`: static + zero-param exp_centroid
      - `session`: tiny HSTU causal session transformer only
      - `blended`: static + HSTU causal session transformer

    When `cross_artist_only=True` and `artist_of_idx` is provided, strictly filters transitions and
    candidate ranking pool to tracks by a DIFFERENT artist than `t_{m-1}` (no album-order cheating!).
    """
    samples = [s for s in test_samples if (not in_session_only or s.in_session)]
    if exclude_self_repeat:
        samples = [s for s in samples if s.target_idx != s.prev_idx]
    if cross_artist_only and artist_of_idx is not None:
        samples = [
            s for s in samples
            if artist_of_idx[s.target_idx] and artist_of_idx[s.target_idx] != artist_of_idx[s.prev_idx]
        ]
    if pool_mask is not None:
        samples = [s for s in samples if bool(pool_mask[s.target_idx])]
    if not samples:
        return {"n_eval": 0}
    if len(samples) > max_eval:
        idx_sub = np.linspace(0, len(samples) - 1, max_eval, dtype=int)
        samples = [samples[i] for i in idx_sub]

    V = F.normalize(torch.from_numpy(item_vecs.astype(np.float32)), dim=-1)
    V_np = V.numpy()
    valid_pool = np.where(pool_mask)[0] if pool_mask is not None else np.arange(len(item_vecs))
    inv_pool = np.full(len(item_vecs), -1, dtype=np.int64)
    inv_pool[valid_pool] = np.arange(len(valid_pool))
    pool_artists = np.array([artist_of_idx[i] for i in valid_pool]) if artist_of_idx is not None else None

    st_p = static_scores[valid_pool].astype(np.float64)
    st_z = (st_p - st_p.mean()) / (st_p.std() + 1e-6)
    V_pool = V_np[valid_pool]  # (P, D)

    model = model.to(device).eval()
    V_dev = V.to(device)

    names = ("static", "exp_centroid", "exp_blended", "session", "blended")
    hits = {nm: 0 for nm in names}
    ndcgs = {nm: 0.0 for nm in names}
    mrrs = {nm: 0.0 for nm in names}
    n_valid = 0

    B = 256
    for start in range(0, len(samples), B):
        batch = samples[start : start + B]
        b_h = torch.from_numpy(np.stack([s.hist_idx for s in batch])).to(device)
        b_ctx = torch.from_numpy(np.stack([s.ctx for s in batch])).to(device)
        b_msk = torch.from_numpy(np.stack([s.mask for s in batch])).to(device)
        b_ts = torch.from_numpy(np.stack([s.ts for s in batch])).to(device)

        q, conf = model(V_dev[b_h], b_ctx, b_msk, b_ts)
        q_np = q.cpu().numpy()
        conf_np = conf.cpu().numpy()
        sess_sims = q_np @ V_pool.T  # (b, P)

        # Zero-parameter exponential-decay session centroid + skip-subtraction baseline
        exp_qs = np.zeros_like(q_np)
        for bi, s in enumerate(batch):
            valid_pos = np.where(s.mask)[0]
            if len(valid_pos) == 0:
                continue
            acc = np.zeros(V_np.shape[1], dtype=np.float32)
            for age_i, pos in enumerate(reversed(valid_pos)):
                sign = float(s.ctx[pos, 4])  # +1.0 for play/complete, -1.0 for skip
                acc += (exp_gamma ** age_i) * sign * V_np[s.hist_idx[pos]]
            nrm = float(np.linalg.norm(acc))
            if nrm > 1e-6:
                exp_qs[bi] = acc / nrm
        exp_sims = exp_qs @ V_pool.T

        for bi, s in enumerate(batch):
            tgt_p = int(inv_pool[s.target_idx])
            if tgt_p < 0:
                continue
            prev_p = int(inv_pool[s.prev_idx]) if exclude_self_repeat else -1
            same_art_mask = None
            if cross_artist_only and pool_artists is not None:
                prev_a = artist_of_idx[s.prev_idx]
                same_art_mask = (pool_artists == prev_a)

            se = sess_sims[bi].astype(np.float64)
            se_z = (se - se.mean()) / (se.std() + 1e-6)
            ex = exp_sims[bi].astype(np.float64)
            ex_z = (ex - ex.mean()) / (ex.std() + 1e-6)
            bl = (1.0 - blend_alpha * float(conf_np[bi])) * st_z + (blend_alpha * float(conf_np[bi])) * se_z
            ex_bl = (1.0 - blend_alpha * 0.7) * st_z + (blend_alpha * 0.7) * ex_z

            for name, sc in (
                ("static", st_z),
                ("exp_centroid", ex_z),
                ("exp_blended", ex_bl),
                ("session", se_z),
                ("blended", bl),
            ):
                arr = sc.copy()
                if prev_p >= 0:
                    arr[prev_p] = -1e9
                if same_art_mask is not None:
                    arr[same_art_mask] = -1e9
                    arr[tgt_p] = sc[tgt_p]
                # Audit #6 P0-11: fail closed on NaN/Inf scores so IEEE-754 NaN comparisons
                # can never fabricate rank=0.5 (hit@20=1.0, ndcg=1.71, mrr=2.0).
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite score detected in eval_next_session ({name})")
                tgt_sc = arr[tgt_p]
                # Expected average tie rank (RANK-03): all-zero/constant scores get (P+1)/2, never optimistic rank=1!
                n_gt = int((arr > tgt_sc).sum())
                n_eq = int((arr == tgt_sc).sum())
                rank = float(n_gt) + 0.5 * float(n_eq + 1)
                if rank <= k:
                    hits[name] += 1
                    ndcgs[name] += 1.0 / math.log2(rank + 1.0)
                mrrs[name] += 1.0 / rank
            n_valid += 1

    model.cpu()
    if n_valid == 0:
        return {"n_eval": 0}
    out = {
        "n_eval": n_valid,
        "pool_size": int(len(valid_pool)),
        "k": k,
        "blend_alpha": blend_alpha,
        "cross_artist_only": cross_artist_only,
        "exclude_self_repeat": exclude_self_repeat,
    }
    for name in names:
        out[name] = {
            f"hit@{k}": round(hits[name] / n_valid, 4),
            f"ndcg@{k}": round(ndcgs[name] / n_valid, 4),
            "mrr": round(mrrs[name] / n_valid, 4),
        }
    return out


def save_session_encoder(model: CausalSessionTransformer, path: str | Path, meta: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "kw": {
                "item_dim": model.item_dim,
                "d_model": model.d_model,
                "n_layers": model.n_layers,
                "n_heads": model.n_heads,
                "max_len": model.max_len,
            },
            "meta": meta,
        },
        p,
    )


def load_session_encoder(path: str | Path) -> tuple[CausalSessionTransformer, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CausalSessionTransformer(**ck["kw"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck.get("meta", {})


@torch.no_grad()
def live_session_bonus(
    cfg: Config,
    store: EmbeddingStore,
    candidate_keys: list[str],
    *,
    now_ts: int | None = None,
    session_weight: float = 0.35,
    mode: str = "exp_centroid",
    decay: float = 0.65,
    skip_beta: float = 0.45,
) -> tuple[dict[str, float], dict]:
    """Compute per-item live session mood bonus from recent plays in library.db.

    Defaults to `exp_centroid` (zero-param exponential-decay session centroid + skip-subtraction),
    which beat tiny HSTU on strictly different-artist next-track eval (`session/next-cross-artist`).
    Set `mode="hstu"` to use a trained `session_encoder.pt` checkpoint when present.
    Returns ({key: bonus_z}, info). Falls back cleanly to empty bonus on cold-start.
    """
    mod_dir = cfg.path("paths.models_dir")
    sess_p = mod_dir / "session_encoder.pt"
    emb_p = mod_dir / "taste_emb.npy"
    keys_p = mod_dir / "taste_emb_keys.json"
    if not (emb_p.exists() and keys_p.exists()) or not candidate_keys:
        return {}, {"active": False, "reason": "missing_taste_embeddings"}

    import json
    import time as _time

    emb_keys = json.loads(keys_p.read_text())
    emb_mat = np.load(emb_p).astype(np.float32)
    emb_mat = emb_mat / (np.linalg.norm(emb_mat, axis=1, keepdims=True) + 1e-8)
    k2i = {k: i for i, k in enumerate(emb_keys)}

    use_hstu = (mode == "hstu") and sess_p.exists()
    model = None
    max_len = 12
    if use_hstu:
        model, _meta = load_session_encoder(sess_p)
        if emb_mat.shape[1] != model.item_dim:
            use_hstu = False
            model = None
        else:
            max_len = model.max_len

    con = connect(cfg.path("paths.db"))
    recent: list[tuple[int, str, float]] = []
    for tid, ts in con.execute("SELECT track_id, ts FROM play_matches ORDER BY ts DESC LIMIT 60"):
        k = f"track:{tid}"
        if k in k2i:
            recent.append((int(ts), k, 1.0))
    for cid, ts in con.execute("SELECT candidate_id, ts FROM history_plays ORDER BY ts DESC LIMIT 40"):
        k = f"candidate:{cid}"
        if k in k2i:
            recent.append((int(ts), k, 1.0))
    for t, i, action, ts in con.execute(
        "SELECT item_type, item_id, action, ts FROM feedback ORDER BY ts DESC LIMIT 30"
    ):
        k = f"{t}:{i}"
        if k in k2i:
            sk = -1.0 if action in ("skip", "skipped", "dislike", "hate", "delete") else 1.0
            recent.append((int(ts), k, sk))
    con.close()

    if len(recent) < 2:
        return {}, {"active": False, "reason": "cold_start"}
    recent.sort(key=lambda x: x[0])
    window = recent[-max_len:]
    L = len(window)
    now = int(now_ts or _time.time())
    gap_s = int(cfg.get("listening.session_gap_minutes", 30)) * 60

    if use_hstu and model is not None:
        vecs = np.zeros((1, max_len, model.item_dim), dtype=np.float32)
        ctx = np.zeros((1, max_len, CTX_DIM), dtype=np.float32)
        msk = np.zeros((1, max_len), dtype=bool)
        ts_a = np.zeros((1, max_len), dtype=np.float32)
        t0 = window[0][0]
        for j, (ts, k, sk) in enumerate(window):
            vecs[0, j] = emb_mat[k2i[k]]
            msk[0, j] = True
            ts_a[0, j] = float(ts - t0)
            dt_prev = float(max(0, ts - window[j - 1][0])) if j > 0 else float(gap_s)
            dt_q = float(max(0, now - ts))
            ctx[0, j] = [
                math.log1p(min(dt_prev, 1e6)) / 10.0,
                math.log1p(min(dt_q, 1e6)) / 10.0,
                1.0 if dt_prev <= gap_s else 0.0,
                0.3,
                sk,
            ]
        q, conf = model(
            torch.from_numpy(vecs),
            torch.from_numpy(ctx),
            torch.from_numpy(msk),
            torch.from_numpy(ts_a),
        )
        q_np = q[0].numpy()
        conf_v = float(conf[0].item())
        engine = "hstu"
    else:
        # Zero-param exponential-decay session centroid + skip-subtraction (verified winner on cross-artist eval)
        pos_q = np.zeros(emb_mat.shape[1], dtype=np.float32)
        neg_q = np.zeros(emb_mat.shape[1], dtype=np.float32)
        w_pos = 0.0
        w_neg = 0.0
        for rank_from_end, (_ts, k, sk) in enumerate(reversed(window)):
            w = float(decay ** rank_from_end)
            v = emb_mat[k2i[k]]
            if sk < 0.0:
                neg_q += w * v
                w_neg += w
            else:
                pos_q += w * v
                w_pos += w
        if w_pos <= 0.0:
            return {}, {"active": False, "reason": "no_positive_recent_plays"}
        q_np = pos_q / (np.linalg.norm(pos_q) + 1e-8)
        if w_neg > 0.0:
            q_np = q_np - float(skip_beta) * (neg_q / (np.linalg.norm(neg_q) + 1e-8))
            q_np = q_np / (np.linalg.norm(q_np) + 1e-8)
        conf_v = 1.0
        engine = "exp_centroid"

    valid_c = [(k, k2i[k]) for k in candidate_keys if k in k2i]
    if not valid_c:
        return {}, {"active": False, "reason": "no_candidate_embeddings"}
    c_idx = np.array([i for _, i in valid_c], dtype=np.int64)
    sims = emb_mat[c_idx] @ q_np
    z = (sims - sims.mean()) / (sims.std() + 1e-6)
    eff_w = float(session_weight) * conf_v
    bonuses = {k: float(eff_w * zv) for (k, _), zv in zip(valid_c, z)}
    return bonuses, {
        "active": True, "engine": engine, "confidence": round(conf_v, 4),
        "context_len": L, "eff_weight": round(eff_w, 4),
    }
