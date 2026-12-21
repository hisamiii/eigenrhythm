#!/usr/bin/env python3
"""Production Phase 3 Training Worker for `#581` `UserTasteTransformer` (SFT + Flag-Gated Phase 3b DPO).

Designed to run immediately once `encoder_v2.2` finishes & passes eval, training `UserTasteTransformer`
(`small` / `base` / `medium` `10M-30M` params) on frozen `encoder_v2.2` track embeddings (all 8 acoustic
heads including `acoustic_mrl_emb` + `cf_emb` + `CrucibleSessionScoringHead` + `SkipVetoHead`) across
`290k+` clean zero-leakage users.

Production invariants (aligned with `scripts/w3_train_worker.py` & `AGENTS.md`):
  1. **Zero-sync `torch.compile(mode="default")`**: fused single-graph `TasteForwardLossModule`
     with `0` Dynamo graph breaks, `0` per-step `.item()` GPU->CPU syncs on non-log steps,
     `AdamW(fused=True)` on CUDA, and vectorized `_foreach_lerp_` EMA (`TasteModelEMA`).
  2. **Fail-closed NaN/Inf guards**: checks accumulated loss finiteness periodically, checks
     loss & grad-norm finiteness on log steps before `opt.step()`, and verifies every tensor in
     `model_state` + `ema_state` is strictly finite BEFORE atomic checkpoint write or HF upload.
  3. **Fail-closed preflight MFU / neural health / resume / zero-leakage gate** before training.
  4. **Disjoint held-out user validation**: reports `bits_per_play`, `bits_saved_vs_uniform`,
     `bits_saved_vs_pop`, `NDCG@20`, `Hit@20`, `Recall@100`, `MRR`, and `ROC-AUC` with exact
     null-sanity midpoint / tie-group expectation so collapsed or NaN models can NEVER score `1.0`.
  5. **Flag-gated Phase 3b offline discovery-RL / DPO stage (`--enable-dpo`, OFF by default)**:
     refines converged SFT `TasteXfmr` on `(chosen = unseen completed tracks, rejected = implicit
     skips dt < 0.4 * dur_prev / high-logit popularity traps / hard negatives)` with KL anchoring
     to the frozen SFT model and inverse-popularity novelty weighting.
  6. **Isolated HF namespace**: defaults to `hisamiii/eigenrhythm-cache/p9_tastexfmr_checkpoints/`
     and rejects reserved `wave3_v2*` prefixes.
  7. **0-CU / 0-GPU / 0-HF `--dry-run`**: validates preset, param count, zero item-ID tables,
     HF prefix isolation, compile/DPO plans, and prints JSON summary without touching GPU or HF.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from eigenrhythm.device import is_tpu_device, is_xla_device, resolve_torch_device
from eigenrhythm.taste_xfmr.dpo import (
    TasteDPOForwardLossModule,
    TasteXfmrDPOConfig,
    TasteXfmrDPOLoss,
    build_indexed_dpo_modules,
    mine_dpo_preference_indices,
    should_compile_dpo_ref_module,
)
from eigenrhythm.taste_xfmr.model import TasteXfmrConfig, TrackAudioFeatures, UserTasteTransformer
from eigenrhythm.taste_xfmr.train import (
    DEFAULT_P9_HF_CKPT_PREFIX,
    CatalogAudioStore,
    TasteLossConfig,
    TasteModelEMA,
    TastePreflightConfig,
    TasteTrainConfig,
    _amp_autocast_ctx,
    _device_sync,
    _move_batch_to_device,
    build_cosine_warmup_scheduler,
    build_taste_dataloaders,
    build_taste_optimizer_param_groups,
    evaluate_val_loader_bits,
    load_taste_checkpoint,
    maybe_compile_taste_module,
    maybe_fit_catalog_mean_from_loader,
    push_checkpoint_to_hf,
    resolve_batch_audio,
    save_taste_checkpoint,
    should_use_catalog_on_device,
    train_taste_xfmr,
    validate_p9_hf_ckpt_prefix,
)

log = logging.getLogger("p9_tastexfmr_worker")


@dataclass
class P9WorkerConfig:
    """Configuration for Phase 3 SFT (+ optional flag-gated Phase 3b DPO) worker."""

    preset: str = "base"  # tiny (~1M), small (~10.9M), base (~10.9M), medium (~25.4M), large (~47M)
    v22_all_heads: bool = True  # all 8 encoder_v2.2 acoustic heads including acoustic_mrl_emb
    acoustic_mrl_dim: int | None = None  # None -> auto (256 if v22_all_heads else 0); set 0 for v2.1 embeddings
    cf_mode: str = "s1_cf"  # "s1_cf" (includes cf_emb) or "0pct_cf" (pure audio, cf_dim=0)
    cf_dim: int | None = None  # None -> auto-detect from catalog store (256 legacy / 512 v2.3.1) when s1_cf
    cf_dropout_prob: float = 0.25
    shard_dir: str | None = None
    catalog_audio_path: str | None = None
    catalog_name: str | None = None
    work_dir: str = "data/p9_tastexfmr_work"
    # SFT training hyperparameters
    batch_size: int = 256
    hist_len: int = 64
    n_candidates: int = 128
    steps: int = 20_000
    warmup_steps: int = 500
    lr: float = 6e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    use_bf16: bool = True
    use_compile: bool = True
    compile_mode: str = "default"
    compile_backend: str | None = None
    max_catalog_size: int | None = None
    drop_last: bool | None = None
    gather_bf16: bool | None = None
    catalog_on_device: bool | None = None
    catalog_on_device_max_gib: float = 8.0
    nan_check_every: int = 50
    ema_decay: float = 0.999
    eval_every: int = 500
    eval_max_batches: int = 32
    ckpt_every: int = 1_000
    log_every: int = 50
    num_workers: int = 0
    seed: int = 42
    # Preflight gate
    run_preflight: bool = True
    preflight_seconds: float = 30.0
    min_mfu_pct: float = 35.0
    # HF checkpoint persistence (strictly isolated from wave3_v2*)
    push_hf: bool = False
    hf_repo: str = "hisamiii/eigenrhythm-cache"
    hf_ckpt_prefix: str = DEFAULT_P9_HF_CKPT_PREFIX
    resume_from: str | None = None
    device: str = "auto"
    # Phase 3b offline discovery-RL / DPO (FLAG-GATED, OFF by default in SFT)
    enable_dpo: bool = False
    dpo_only: bool = False
    dpo_use_ema_init: bool = True
    dpo_steps: int = 2_000
    dpo_warmup_steps: int = 100
    dpo_lr: float = 1e-4
    dpo_beta: float = 0.10
    dpo_kl_weight: float = 0.10
    dpo_novelty_alpha: float = 0.50
    dpo_skip_dt_ratio: float = 0.40
    dpo_logit_scale_anchor_weight: float = 0.10
    dpo_max_logit_scale_drift: float = 0.25
    dpo_eval_every: int = 250
    dpo_ref_ckpt: str | None = None

    def __post_init__(self) -> None:
        if self.cf_mode not in ("s1_cf", "0pct_cf"):
            raise ValueError(f"cf_mode must be 's1_cf' or '0pct_cf', got {self.cf_mode!r}")
        self.hf_ckpt_prefix = validate_p9_hf_ckpt_prefix(self.hf_ckpt_prefix)


def resolve_worker_device_plan(
    wcfg: P9WorkerConfig,
    *,
    device_override: torch.device | str | None = None,
) -> dict[str, Any]:
    """Resolve TPU/CUDA/ROCm/CPU runtime knobs cleanly without initializing accelerator memory."""
    if device_override is not None:
        dev = torch.device(device_override)
    else:
        dev = resolve_torch_device(wcfg.device)
    is_tpu = is_tpu_device(dev)
    is_xla = is_xla_device(dev)
    eff_bf16 = bool(wcfg.use_bf16) and dev.type in ("cuda", "tpu", "xla", "cpu")
    compile_backend = (
        wcfg.compile_backend
        if wcfg.compile_backend is not None
        else ("tpu" if is_tpu else None)
    )
    drop_last_train = (is_tpu or is_xla) if wcfg.drop_last is None else bool(wcfg.drop_last)
    if wcfg.gather_bf16 is True and not eff_bf16:
        raise ValueError("Cannot enable --gather-bf16 when BF16 autocast is disabled (--no-bf16)")
    gather_bf16 = (is_tpu and eff_bf16) if wcfg.gather_bf16 is None else bool(wcfg.gather_bf16)
    cat_on_dev_dtype = "bfloat16" if (eff_bf16 and gather_bf16) else "float32"
    if wcfg.catalog_on_device is True:
        cat_on_dev_plan = True
        cat_on_dev_mode = "explicit_on"
    elif wcfg.catalog_on_device is False:
        cat_on_dev_plan = False
        cat_on_dev_mode = "explicit_off"
    else:
        cat_on_dev_plan = bool(is_tpu or is_xla)
        cat_on_dev_mode = "auto_tpu_under_limit" if cat_on_dev_plan else "auto_off"
    dpo_compile_ref = should_compile_dpo_ref_module(
        enable_compile=bool(wcfg.use_compile),
        backend=compile_backend,
        device=dev,
    )
    return {
        "device": str(dev),
        "device_type": dev.type,
        "is_tpu": is_tpu,
        "is_xla": is_xla,
        "use_bf16": eff_bf16,
        "adamw_fused": bool(dev.type == "cuda"),
        "clip_grad_foreach": bool(dev.type == "cuda"),
        "compile_backend": compile_backend,
        "dpo_compile_ref": dpo_compile_ref,
        "drop_last_train": drop_last_train,
        "gather_bf16": gather_bf16,
        "catalog_on_device": cat_on_dev_plan,
        "catalog_on_device_mode": cat_on_dev_mode,
        "catalog_on_device_dtype": cat_on_dev_dtype,
        "catalog_on_device_max_gib": float(wcfg.catalog_on_device_max_gib),
        "max_catalog_size": int(wcfg.max_catalog_size) if wcfg.max_catalog_size is not None else None,
    }


def build_p9_model_config(
    wcfg: P9WorkerConfig,
    *,
    detected_cf_dim: int | None = None,
) -> TasteXfmrConfig:
    """Build `TasteXfmrConfig` wired for frozen `encoder_v2.1`/`v2.2`/`v2.3.1` embeddings (256-d or 512-d `cf_emb`)."""
    include_cf = wcfg.cf_mode == "s1_cf"
    eff_cf_dim = 0
    if include_cf:
        if wcfg.cf_dim is not None:
            eff_cf_dim = int(wcfg.cf_dim)
        elif detected_cf_dim is not None and int(detected_cf_dim) > 0:
            eff_cf_dim = int(detected_cf_dim)
        else:
            eff_cf_dim = 256
    if wcfg.v22_all_heads:
        mrl_dim = 256 if wcfg.acoustic_mrl_dim is None else int(wcfg.acoustic_mrl_dim)
        return TasteXfmrConfig.with_v22_heads(
            wcfg.preset,
            acoustic_mrl_dim=mrl_dim,
            include_cf=(eff_cf_dim > 0),
            cf_dim=eff_cf_dim,
            cf_dropout_prob=float(wcfg.cf_dropout_prob) if eff_cf_dim > 0 else 0.0,
        )
    return TasteXfmrConfig.from_preset(
        wcfg.preset,
        cf_dim=eff_cf_dim,
        cf_dropout_prob=float(wcfg.cf_dropout_prob) if eff_cf_dim > 0 else 0.0,
    )


def run_dpo_post_training(
    policy_model: UserTasteTransformer,
    train_loader: DataLoader,
    *,
    val_loader: DataLoader | None = None,
    pop_prior: np.ndarray | None = None,
    wcfg: P9WorkerConfig,
    ref_ckpt_path: str | Path | None = None,
    work_dir: str | Path,
    device: torch.device,
    device_catalog: TrackAudioFeatures | None = None,
) -> dict[str, Any]:
    """Flag-gated Phase 3b offline discovery-RL / DPO refinement anchored to frozen SFT `TasteXfmr`."""
    raw_policy = getattr(policy_model, "_orig_mod", policy_model)
    raw_policy = raw_policy.to(device)
    if device_catalog is not None and device_catalog.stream_compact.device != device:
        device_catalog = device_catalog.to(device=device)
    catalog_n_items = int(device_catalog.stream_compact.shape[0]) if device_catalog is not None else None

    # Build frozen SFT reference model (either from explicit SFT ckpt or deep copy of starting SFT policy)
    ref_model = copy.deepcopy(raw_policy).to(device)
    if ref_ckpt_path is not None:
        ckpt = load_taste_checkpoint(ref_ckpt_path, model=ref_model, restore_rng=False, map_location=device)
        load_taste_checkpoint(ref_ckpt_path, model=raw_policy, restore_rng=False, map_location=device)
        if bool(wcfg.dpo_use_ema_init) and isinstance(ckpt.get("ema_state"), dict):
            shadow = ckpt["ema_state"].get("shadow")
            if isinstance(shadow, dict) and shadow:
                ref_sd = ref_model.state_dict()
                pol_sd = raw_policy.state_dict()
                for name, val in shadow.items():
                    if name in ref_sd:
                        ref_sd[name] = val.to(device=ref_sd[name].device, dtype=ref_sd[name].dtype)
                        pol_sd[name] = val.to(device=pol_sd[name].device, dtype=pol_sd[name].dtype)
                ref_model.load_state_dict(ref_sd, strict=True)
                raw_policy.load_state_dict(pol_sd, strict=True)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()
    # Refresh catalog_mean cleanly against the active starting SFT/EMA weights before DPO
    # so neither policy nor frozen ref inherits a stale or zero-initialized catalog_mean buffer.
    if raw_policy.cfg.use_catalog_mean_center and raw_policy.catalog_mean is not None:
        if maybe_fit_catalog_mean_from_loader(
            raw_policy, train_loader, seed=int(wcfg.seed), device_catalog=device_catalog
        ):
            if ref_model.catalog_mean is not None:
                ref_model.catalog_mean.copy_(raw_policy.catalog_mean)
        elif ref_model.catalog_mean is not None:
            ref_model.catalog_mean.copy_(raw_policy.catalog_mean)

    dpo_cfg = TasteXfmrDPOConfig(
        beta=float(wcfg.dpo_beta),
        kl_anchor_weight=float(wcfg.dpo_kl_weight),
        novelty_alpha=float(wcfg.dpo_novelty_alpha),
        skip_dt_ratio=float(wcfg.dpo_skip_dt_ratio),
        logit_scale_anchor_weight=float(wcfg.dpo_logit_scale_anchor_weight),
        max_logit_scale_drift=float(wcfg.dpo_max_logit_scale_drift),
    )
    dpo_crit = TasteXfmrDPOLoss(dpo_cfg)
    dpo_step_mod = TasteDPOForwardLossModule(raw_policy, ref_model, dpo_crit, match_eval_stochasticity=True)

    # Optional compiled single-graph indexed ref + DPO wrappers when catalog is resident in HBM.
    # On TPU (#620), keep `TasteIndexedRefLogitsModule` eager by default while keeping
    # `TasteIndexedDPOForwardLossModule` compiled to avoid TorchTPU eval/no_grad NaN corruption.
    compiled_ref_mod: torch.nn.Module | None = None
    compiled_dpo_mod: torch.nn.Module | None = None
    dpo_ref_compiled = False
    if device_catalog is not None and bool(wcfg.use_compile):
        compile_backend = (
            wcfg.compile_backend
            if wcfg.compile_backend is not None
            else ("tpu" if is_tpu_device(device) else None)
        )
        compiled_ref_mod, compiled_dpo_mod = build_indexed_dpo_modules(
            raw_policy,
            ref_model,
            dpo_crit,
            device_catalog,
            enable_compile=True,
            compile_mode=str(wcfg.compile_mode),
            backend=compile_backend,
            device=device,
            fullgraph=False,
            match_eval_stochasticity=True,
            compile_fn=maybe_compile_taste_module,
        )
        dpo_ref_compiled = should_compile_dpo_ref_module(
            enable_compile=True,
            backend=compile_backend,
            device=device,
        )

    opt = torch.optim.AdamW(
        build_taste_optimizer_param_groups(raw_policy, weight_decay=float(wcfg.weight_decay)),
        lr=float(wcfg.dpo_lr),
        fused=(device.type == "cuda"),
    )
    sched = build_cosine_warmup_scheduler(
        opt,
        warmup_steps=int(wcfg.dpo_warmup_steps),
        total_steps=int(wcfg.dpo_steps),
        min_lr_ratio=float(wcfg.min_lr_ratio),
    )
    ema = TasteModelEMA(raw_policy, decay=float(wcfg.ema_decay))
    ref_log_scale_val = float(ref_model.maxsim_head.log_logit_scale.detach().item())
    ref_log_temp_val = float(ref_model.log_temperature.detach().item())
    max_scale_drift = float(dpo_cfg.max_logit_scale_drift)
    min_log_temp = math.log(float(raw_policy.cfg.min_temperature))
    max_log_temp = math.log(float(raw_policy.cfg.max_temperature))
    use_bf16 = bool(wcfg.use_bf16) and device.type in ("cuda", "tpu", "xla", "cpu")
    amp_ctx_factory = lambda: _amp_autocast_ctx(device, use_bf16)

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pop_t = torch.from_numpy(np.asarray(pop_prior, dtype=np.float32)).to(device) if pop_prior is not None else None
    if pop_t is not None and catalog_n_items is not None and int(pop_t.shape[0]) < int(catalog_n_items):
        raise ValueError(
            f"pop_prior length ({int(pop_t.shape[0])}) < device_catalog items ({int(catalog_n_items)})"
        )
    bounds_cap = catalog_n_items if catalog_n_items is not None else (int(pop_t.shape[0]) if pop_t is not None else None)

    epoch = 0
    data_iter = iter(train_loader)

    def _next_batch() -> dict[str, Any]:
        nonlocal epoch, data_iter
        try:
            return next(data_iter)
        except StopIteration:
            epoch += 1
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)
            data_iter = iter(train_loader)
            return next(data_iter)

    loss_history: list[dict[str, float]] = []
    eval_history: list[dict[str, Any]] = []
    best_val_ndcg = -1.0
    ckpt_dpo_best: Path | None = None
    ckpt_dpo_latest: Path | None = None
    pushed_hf_paths: list[str] = []

    grad_accum = max(1, int(wcfg.grad_accum_steps))
    log_every = max(1, int(wcfg.log_every))
    eval_every = max(1, int(wcfg.dpo_eval_every))
    nan_check_every = max(1, int(wcfg.nan_check_every))

    loss_accum_tensor: torch.Tensor | None = None
    loss_accum_count = 0

    def _flush_finite_check(cur_step: int) -> None:
        nonlocal loss_accum_tensor, loss_accum_count
        if loss_accum_tensor is not None:
            _device_sync(device)
            ok = bool(torch.isfinite(loss_accum_tensor).item())
            if not ok:
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Fail-closed NaN/Inf guard triggered in Phase 3b DPO at step {cur_step}: "
                    "accumulated loss is non-finite"
                )
            loss_accum_tensor = None
            loss_accum_count = 0

    for step in range(1, int(wcfg.dpo_steps) + 1):
        dpo_step_mod.train()
        opt.zero_grad(set_to_none=True)
        is_log = (step == 1) or (step % log_every == 0) or (step == int(wcfg.dpo_steps))
        is_eval = (val_loader is not None) and (step % eval_every == 0 or step == int(wcfg.dpo_steps))

        step_loss_tensor: torch.Tensor | None = None
        metrics_accum: dict[str, float] = {}
        use_compiled_indexed_dpo = (
            (compiled_ref_mod is not None)
            and (compiled_dpo_mod is not None)
            and (not is_log)
        )
        for _acc in range(grad_accum):
            batch = _move_batch_to_device(_next_batch(), device, catalog_n_items=bounds_cap)
            eng = batch["hist_engagement"]
            hist_audio: TrackAudioFeatures | None = None
            cand_audio: TrackAudioFeatures | None = None

            # Single frozen SFT reference forward reused for both preference mining and DPO loss/KL
            with torch.no_grad(), amp_ctx_factory():
                if use_compiled_indexed_dpo and ("hist_item_idx" in batch) and ("cand_item_idx" in batch):
                    assert compiled_ref_mod is not None
                    ref_logits = compiled_ref_mod(
                        batch["hist_item_idx"],
                        batch["cand_item_idx"],
                        eng.completion_ratio,
                        eng.play_count,
                        eng.recency_sec,
                        eng.delta_prev_sec,
                        eng.session_boundary,
                        batch["hist_mask"],
                        rel_age_days=eng.rel_age_days,
                        prev_is_skip_proxy=eng.prev_is_skip_proxy,
                        is_skip_proxy=eng.is_skip_proxy,
                        causal_completion_v2=eng.causal_completion_v2,
                    )
                else:
                    hist_audio, cand_audio = resolve_batch_audio(batch, device_catalog)
                    ref_probe = ref_model(
                        hist_audio,
                        eng,
                        batch["hist_mask"],
                        cand_audio=cand_audio,
                    )
                    ref_logits = ref_probe["logits"]
            cand_pop = None
            if pop_t is not None and "cand_item_idx" in batch:
                c_idx = batch["cand_item_idx"]
                cand_pop = torch.index_select(pop_t, 0, c_idx.reshape(-1)).reshape(c_idx.shape)

            seen_cand_mask = batch.get("seen_cand_mask")
            if seen_cand_mask is None and "hist_item_idx" in batch and "cand_item_idx" in batch:
                eq_seen = batch["cand_item_idx"].long().unsqueeze(-1) == batch["hist_item_idx"].long().unsqueeze(1)
                if "hist_mask" in batch:
                    eq_seen = eq_seen & batch["hist_mask"].bool().unsqueeze(1)
                seen_cand_mask = eq_seen.any(dim=-1)
            mined = mine_dpo_preference_indices(
                ref_logits,
                batch["pos_mask"],
                cand_valid_mask=batch.get("cand_valid_mask"),
                skip_cand_mask=batch.get("skip_cand_mask"),
                cand_dt_sec=batch.get("cand_dt_sec"),
                cand_dur_prev_sec=batch.get("cand_dur_prev_sec"),
                hist_dt_sec=batch.get("hist_dt_sec", eng.delta_prev_sec),
                hist_dur_prev_sec=batch.get("hist_dur_prev_sec"),
                hist_session_boundary=eng.session_boundary,
                skip_dt_ratio=float(dpo_cfg.skip_dt_ratio),
                seen_cand_mask=seen_cand_mask,
                hist_item_idx=batch.get("hist_item_idx"),
                hist_mask=batch.get("hist_mask"),
                cand_item_idx=batch.get("cand_item_idx"),
                cand_pop=cand_pop,
                pop_trap_quantile=float(dpo_cfg.pop_trap_quantile),
            )

            m_acc: dict[str, float] = {}
            with amp_ctx_factory():
                if use_compiled_indexed_dpo and ("hist_item_idx" in batch) and ("cand_item_idx" in batch):
                    assert compiled_dpo_mod is not None
                    loss = compiled_dpo_mod(
                        batch["hist_item_idx"],
                        batch["cand_item_idx"],
                        eng.completion_ratio,
                        eng.play_count,
                        eng.recency_sec,
                        eng.delta_prev_sec,
                        eng.session_boundary,
                        batch["hist_mask"],
                        mined["chosen_idx"],
                        mined["rejected_idx"],
                        chosen_pop=mined.get("chosen_pop"),
                        pair_valid_mask=mined["pair_valid_mask"],
                        cand_valid_mask=batch.get("cand_valid_mask"),
                        seen_cand_mask=seen_cand_mask,
                        ref_logits=ref_logits,
                        rel_age_days=eng.rel_age_days,
                        prev_is_skip_proxy=eng.prev_is_skip_proxy,
                        is_skip_proxy=eng.is_skip_proxy,
                        causal_completion_v2=eng.causal_completion_v2,
                    )
                else:
                    if hist_audio is None or cand_audio is None:
                        hist_audio, cand_audio = resolve_batch_audio(batch, device_catalog)
                    assert cand_audio is not None
                    loss, m_acc = dpo_step_mod(
                        hist_audio,
                        eng,
                        batch["hist_mask"],
                        cand_audio,
                        mined["chosen_idx"],
                        mined["rejected_idx"],
                        chosen_pop=mined.get("chosen_pop"),
                        pair_valid_mask=mined["pair_valid_mask"],
                        cand_valid_mask=batch.get("cand_valid_mask"),
                        seen_cand_mask=seen_cand_mask,
                        ref_logits=ref_logits,
                        return_metrics=is_log,
                    )

            (loss / float(grad_accum)).backward()
            loss_detached = loss.detach() / float(grad_accum)
            step_loss_tensor = loss_detached if step_loss_tensor is None else (step_loss_tensor + loss_detached)
            if is_log:
                for mk, mv in m_acc.items():
                    metrics_accum[mk] = metrics_accum.get(mk, 0.0) + float(mv) / float(grad_accum)

        metrics = metrics_accum
        grad_norm_t: torch.Tensor | None = None
        if float(wcfg.grad_clip) > 0.0:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                raw_policy.parameters(), float(wcfg.grad_clip), foreach=(device.type == "cuda")
            )

        # Fail-closed NaN/Inf guard (log steps + periodic non-log accumulated finite check)
        if step_loss_tensor is not None:
            loss_accum_tensor = (
                step_loss_tensor if loss_accum_tensor is None else (loss_accum_tensor + step_loss_tensor)
            )
            loss_accum_count += 1
        if is_log:
            lv = float(metrics.get("loss_total", float("nan")))
            gn = float(grad_norm_t.detach().item()) if grad_norm_t is not None else 0.0
            if not (math.isfinite(lv) and math.isfinite(gn)):
                opt.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Fail-closed NaN/Inf guard triggered in Phase 3b DPO at step {step}: loss={lv}, grad_norm={gn}"
                )
            metrics["grad_norm"] = gn
            metrics["step"] = float(step)
            metrics["lr"] = float(opt.param_groups[0]["lr"])
            loss_history.append(metrics)
        if (loss_accum_count >= nan_check_every) or is_log or is_eval or (step == int(wcfg.dpo_steps)):
            _flush_finite_check(step)

        opt.step()
        # Clamp logit-scale and temperature drift around frozen SFT reference so val_tau cannot blow up
        if max_scale_drift >= 0.0:
            with torch.no_grad():
                raw_policy.maxsim_head.log_logit_scale.clamp_(
                    max(0.0, ref_log_scale_val - max_scale_drift),
                    min(math.log(50.0), ref_log_scale_val + max_scale_drift),
                )
                raw_policy.log_temperature.clamp_(
                    max(min_log_temp, ref_log_temp_val - max_scale_drift),
                    min(max_log_temp, ref_log_temp_val + max_scale_drift),
                )
        sched.step()
        ema.update(raw_policy)

        if is_eval and val_loader is not None:
            with ema.apply_to(raw_policy):
                if maybe_fit_catalog_mean_from_loader(
                    raw_policy, train_loader, seed=int(wcfg.seed) + step, device_catalog=device_catalog
                ):
                    if "catalog_mean" in ema.shadow and raw_policy.catalog_mean is not None:
                        ema.shadow["catalog_mean"].copy_(
                            raw_policy.catalog_mean.detach().to(
                                device=ema.shadow["catalog_mean"].device,
                                dtype=ema.shadow["catalog_mean"].dtype,
                            )
                        )
                val_m = evaluate_val_loader_bits(
                    raw_policy,
                    val_loader,
                    pop_prior=pop_prior,
                    device=device,
                    use_bf16=use_bf16,
                    max_batches=int(wcfg.eval_max_batches),
                    device_catalog=device_catalog,
                )
            if bool(val_m.get("nonfinite_logits", False)):
                raise RuntimeError(f"Fail-closed NaN/Inf guard triggered during DPO val eval at step {step}")
            val_m["step"] = step
            eval_history.append(val_m)
            val_ndcg = float(val_m.get("ndcg@20", 0.0))
            if math.isfinite(val_ndcg) and val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                ckpt_dpo_best = save_taste_checkpoint(
                    out_dir / "ckpt_dpo_best.pt",
                    model=raw_policy,
                    optimizer=opt,
                    scheduler=sched,
                    ema=ema,
                    step=step,
                    extra={"stage": "phase3b_dpo", "best_val_ndcg@20": best_val_ndcg, "val_metrics": val_m},
                )
                if wcfg.push_hf:
                    pushed = push_checkpoint_to_hf(
                        ckpt_dpo_best,
                        hf_repo=wcfg.hf_repo,
                        hf_ckpt_prefix=wcfg.hf_ckpt_prefix,
                        filename="ckpt_dpo_best.pt",
                    )
                    if pushed:
                        pushed_hf_paths.append(pushed)

    _flush_finite_check(int(wcfg.dpo_steps))
    _device_sync(device)
    maybe_fit_catalog_mean_from_loader(
        raw_policy, train_loader, seed=int(wcfg.seed) + int(wcfg.dpo_steps), device_catalog=device_catalog
    )
    ckpt_dpo_latest = save_taste_checkpoint(
        out_dir / "ckpt_dpo_latest.pt",
        model=raw_policy,
        optimizer=opt,
        scheduler=sched,
        ema=ema,
        step=int(wcfg.dpo_steps),
        extra={"stage": "phase3b_dpo", "dpo_cfg": asdict(dpo_cfg)},
    )
    if wcfg.push_hf:
        pushed = push_checkpoint_to_hf(
            ckpt_dpo_latest,
            hf_repo=wcfg.hf_repo,
            hf_ckpt_prefix=wcfg.hf_ckpt_prefix,
            filename="ckpt_dpo_latest.pt",
        )
        if pushed:
            pushed_hf_paths.append(pushed)

    return {
        "schema_version": "taste_xfmr_dpo_summary_v1",
        "dpo_cfg": asdict(dpo_cfg),
        "catalog_on_device": bool(device_catalog is not None),
        "dpo_ref_compiled": bool(dpo_ref_compiled),
        "dpo_policy_compiled": bool(compiled_dpo_mod is not None),
        "steps_completed": int(wcfg.dpo_steps),
        "final_loss": loss_history[-1]["loss_total"] if loss_history else None,
        "best_val_ndcg@20": best_val_ndcg if best_val_ndcg >= 0.0 else None,
        "ckpt_dpo_best": str(ckpt_dpo_best) if ckpt_dpo_best else None,
        "ckpt_dpo_latest": str(ckpt_dpo_latest),
        "pushed_hf_paths": pushed_hf_paths,
        "eval_history": eval_history,
    }


def run_p9_worker(
    wcfg: P9WorkerConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate plan (0 GPU / 0 HF in `dry_run`) or run full Phase 3 SFT (+ optional Phase 3b DPO)."""
    torch.manual_seed(int(wcfg.seed))
    np.random.seed(int(wcfg.seed))
    random.seed(int(wcfg.seed))

    mcfg = build_p9_model_config(wcfg)
    model = UserTasteTransformer(mcfg)
    model.assert_no_item_id_tables()
    n_params = model.param_count()

    dpo_cfg_preview = asdict(
        TasteXfmrDPOConfig(
            beta=float(wcfg.dpo_beta),
            kl_anchor_weight=float(wcfg.dpo_kl_weight),
            novelty_alpha=float(wcfg.dpo_novelty_alpha),
            skip_dt_ratio=float(wcfg.dpo_skip_dt_ratio),
            logit_scale_anchor_weight=float(wcfg.dpo_logit_scale_anchor_weight),
            max_logit_scale_drift=float(wcfg.dpo_max_logit_scale_drift),
        )
    )

    device_plan = resolve_worker_device_plan(wcfg)
    plan = {
        "schema_version": "p9_tastexfmr_worker_plan_v1",
        "dry_run": bool(dry_run),
        "preset": mcfg.preset,
        "n_params": int(n_params),
        "zero_item_id_tables": True,
        "v22_all_heads": bool(wcfg.v22_all_heads),
        "cf_mode": wcfg.cf_mode,
        "catalog_name": wcfg.catalog_name,
        "model_cfg": mcfg.to_dict(),
        "use_compile": bool(wcfg.use_compile),
        "compile_mode": str(wcfg.compile_mode),
        "compile_backend": device_plan["compile_backend"],
        "device_plan": device_plan,
        "max_catalog_size": device_plan["max_catalog_size"],
        "hf_repo": wcfg.hf_repo,
        "hf_ckpt_prefix": validate_p9_hf_ckpt_prefix(wcfg.hf_ckpt_prefix),
        "push_hf": bool(wcfg.push_hf),
        "enable_dpo": bool(wcfg.enable_dpo),
        "dpo_cfg": dpo_cfg_preview if wcfg.enable_dpo else None,
        "worker_cfg": asdict(wcfg),
    }
    if dry_run:
        return plan

    if not wcfg.shard_dir or not wcfg.catalog_audio_path:
        raise ValueError("Must provide both --shard-dir and --catalog-audio-path when not using --dry-run")

    dev = resolve_torch_device(wcfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    include_cf = wcfg.cf_mode == "s1_cf"
    cat_dtype = torch.bfloat16 if device_plan["gather_bf16"] else torch.float32
    store = CatalogAudioStore.from_path(
        wcfg.catalog_audio_path,
        temporal_k=int(mcfg.temporal_k),
        include_global_heads=(int(mcfg.global_acoustic_dim) > 0),
        include_acoustic_mrl=(int(mcfg.acoustic_mrl_dim) > 0),
        include_cf=include_cf,
        max_catalog_size=wcfg.max_catalog_size,
        gather_dtype=cat_dtype,
    )
    if include_cf and store.cf_emb is not None:
        store_cf_dim = int(store.cf_emb.shape[-1])
        if wcfg.cf_dim is not None and int(wcfg.cf_dim) != store_cf_dim:
            raise ValueError(
                f"Configured --cf-dim={int(wcfg.cf_dim)} does not match catalog cf_emb dim={store_cf_dim}"
            )
        if store_cf_dim != int(mcfg.cf_dim):
            log.info(
                "Auto-detected catalog cf_emb dim=%d (updating TasteXfmrConfig from %d -> %d)",
                store_cf_dim,
                int(mcfg.cf_dim),
                store_cf_dim,
            )
            mcfg = build_p9_model_config(wcfg, detected_cf_dim=store_cf_dim)
            model = UserTasteTransformer(mcfg)
            model.assert_no_item_id_tables()
            n_params = model.param_count()
            plan["n_params"] = int(n_params)
            plan["model_cfg"] = mcfg.to_dict()
    use_catalog_on_device, cat_on_dev_info = should_use_catalog_on_device(
        store,
        dev,
        requested=wcfg.catalog_on_device,
        dtype=cat_dtype,
        max_gib=float(wcfg.catalog_on_device_max_gib),
        include_cf=include_cf,
    )
    plan["catalog_on_device_info"] = cat_on_dev_info
    if use_catalog_on_device:
        log.info(
            "Staging catalog audio table on %s (%s): %d tracks, %.3f GiB (%s)",
            dev,
            cat_on_dev_info["reason"],
            store.n_items,
            cat_on_dev_info["estimated_gib"],
            cat_on_dev_info["dtype"],
        )
        device_catalog: TrackAudioFeatures | None = store.to_device_table(
            dev, dtype=cat_dtype, include_cf=include_cf
        )
    else:
        device_catalog = None
    train_loader, val_loader, pop_prior, manifest = build_taste_dataloaders(
        wcfg.shard_dir,
        store,
        batch_size=int(wcfg.batch_size),
        hist_len=int(wcfg.hist_len),
        n_candidates=int(wcfg.n_candidates),
        skip_threshold=float(mcfg.skip_threshold),
        catalog_name=wcfg.catalog_name,
        num_workers=int(wcfg.num_workers),
        seed=int(wcfg.seed),
        drop_last_train=bool(device_plan["drop_last_train"]),
        index_only=use_catalog_on_device,
    )
    if use_catalog_on_device:
        del store

    tcfg = TasteTrainConfig(
        preset=mcfg.preset,
        batch_size=int(wcfg.batch_size),
        hist_len=int(wcfg.hist_len),
        n_candidates=int(wcfg.n_candidates),
        steps=int(wcfg.steps),
        warmup_steps=int(wcfg.warmup_steps),
        lr=float(wcfg.lr),
        min_lr_ratio=float(wcfg.min_lr_ratio),
        weight_decay=float(wcfg.weight_decay),
        grad_clip=float(wcfg.grad_clip),
        grad_accum_steps=int(wcfg.grad_accum_steps),
        use_bf16=bool(wcfg.use_bf16),
        use_compile=bool(wcfg.use_compile),
        compile_mode=str(wcfg.compile_mode),
        compile_backend=device_plan["compile_backend"],
        nan_check_every=int(wcfg.nan_check_every),
        seed=int(wcfg.seed),
        ema_decay=float(wcfg.ema_decay),
        eval_every=int(wcfg.eval_every),
        eval_max_batches=int(wcfg.eval_max_batches),
        ckpt_every=int(wcfg.ckpt_every),
        log_every=int(wcfg.log_every),
        push_hf=bool(wcfg.push_hf),
        hf_repo=wcfg.hf_repo,
        hf_ckpt_prefix=wcfg.hf_ckpt_prefix,
        num_workers=int(wcfg.num_workers),
        catalog_on_device=use_catalog_on_device,
        catalog_on_device_max_gib=float(wcfg.catalog_on_device_max_gib),
    )
    pf_cfg = TastePreflightConfig(
        preflight_seconds=float(wcfg.preflight_seconds),
        min_mfu_pct=float(wcfg.min_mfu_pct),
    )

    sft_summary: dict[str, Any] | None = None
    if not bool(wcfg.dpo_only):
        sft_summary = train_taste_xfmr(
            model,
            train_loader,
            val_loader=val_loader,
            pop_prior=pop_prior,
            tcfg=tcfg,
            loss_cfg=TasteLossConfig(),
            preflight_cfg=pf_cfg,
            work_dir=wcfg.work_dir,
            manifest_path=Path(wcfg.shard_dir) / "manifest.json",
            resume_from=wcfg.resume_from,
            device=dev,
            run_preflight=bool(wcfg.run_preflight),
            device_catalog=device_catalog,
        )
    elif not (wcfg.enable_dpo and wcfg.dpo_ref_ckpt):
        raise ValueError("--dpo-only requires both --enable-dpo and --dpo-ref-ckpt")

    out: dict[str, Any] = {
        "schema_version": "p9_tastexfmr_worker_summary_v1",
        "plan": plan,
        "manifest_counts": manifest.get("counts", {}),
        "sft": sft_summary,
        "dpo": None,
    }

    if wcfg.enable_dpo:
        ref_ckpt = (
            wcfg.dpo_ref_ckpt
            or (sft_summary.get("ckpt_best") if sft_summary else None)
            or (sft_summary.get("ckpt_latest") if sft_summary else None)
        )
        dpo_summary = run_dpo_post_training(
            model,
            train_loader,
            val_loader=val_loader,
            pop_prior=pop_prior,
            wcfg=wcfg,
            ref_ckpt_path=ref_ckpt,
            work_dir=wcfg.work_dir,
            device=dev,
            device_catalog=device_catalog,
        )
        out["dpo"] = dpo_summary

    summary_path = Path(wcfg.work_dir) / "p9_worker_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 3 Production Worker for #581 UserTasteTransformer (SFT + Flag-Gated Phase 3b DPO)"
    )
    p.add_argument("--preset", choices=("tiny", "small", "base", "medium", "large"), default="base")
    p.add_argument("--v22-all-heads", dest="v22_all_heads", action="store_true", default=True)
    p.add_argument("--no-v22-all-heads", dest="v22_all_heads", action="store_false")
    p.add_argument("--acoustic-mrl-dim", type=int, default=None, help="Override acoustic_mrl_dim (set 0 for v2.1).")
    p.add_argument("--cf-mode", choices=("s1_cf", "0pct_cf"), default="s1_cf")
    p.add_argument("--cf-dim", type=int, default=None, help="Override Stage-2 cf_emb dim (auto-detected from catalog: 256 legacy or 512 v2.3.1).")
    p.add_argument("--cf-dropout-prob", type=float, default=0.25)
    p.add_argument("--shard-dir", type=str, default=None)
    p.add_argument("--catalog-audio-path", type=str, default=None)
    p.add_argument("--catalog-name", type=str, default=None, help="Optional catalog selector (e.g. 'p6' or 'ug1k') required for multi-catalog shards.")
    p.add_argument("--work-dir", type=str, default="data/p9_tastexfmr_work")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hist-len", type=int, default=64)
    p.add_argument("--n-candidates", type=int, default=128)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--use-compile", dest="use_compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--compile-backend", type=str, default=None, help="Override torch.compile backend (auto 'tpu' on TorchTPU).")
    p.add_argument("--max-catalog-size", type=int, default=None, help="Optional cap on loaded catalog rows (keeps 100k+ tables bounded).")
    p.add_argument("--drop-last", dest="drop_last", action="store_true", default=None, help="Enforce static drop_last=True on train DataLoader (auto True on TPU).")
    p.add_argument("--no-drop-last", dest="drop_last", action="store_false")
    p.add_argument("--gather-bf16", dest="gather_bf16", action="store_true", default=None, help="Gather CPU catalog slices in bf16 before H2D (auto True on TPU+bf16).")
    p.add_argument("--no-gather-bf16", dest="gather_bf16", action="store_false")
    p.add_argument(
        "--catalog-on-device",
        dest="catalog_on_device",
        action="store_true",
        default=None,
        help="Keep catalog embedding tables resident in TPU/GPU HBM and ship index-only batches (auto on TPU when < 8 GiB).",
    )
    p.add_argument("--no-catalog-on-device", dest="catalog_on_device", action="store_false")
    p.add_argument("--catalog-on-device-max-gib", type=float, default=8.0)
    p.add_argument("--nan-check-every", type=int, default=50)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-max-batches", type=int, default=32)
    p.add_argument("--ckpt-every", type=int, default=1_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-preflight", dest="run_preflight", action="store_false", default=True)
    p.add_argument("--preflight-seconds", type=float, default=30.0)
    p.add_argument("--min-mfu-pct", type=float, default=35.0)
    p.add_argument("--hf-repo", type=str, default="hisamiii/eigenrhythm-cache")
    p.add_argument("--hf-ckpt-prefix", type=str, default=DEFAULT_P9_HF_CKPT_PREFIX)
    p.add_argument("--push-hf", action="store_true", default=False)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    # Flag-gated Phase 3b offline discovery-RL / DPO
    p.add_argument("--enable-dpo", action="store_true", default=False)
    p.add_argument("--dpo-only", action="store_true", default=False, help="Skip SFT and run Phase 3b DPO from --dpo-ref-ckpt.")
    p.add_argument("--no-dpo-ema-init", dest="dpo_use_ema_init", action="store_false", default=True)
    p.add_argument("--dpo-steps", type=int, default=2_000)
    p.add_argument("--dpo-warmup-steps", type=int, default=100)
    p.add_argument("--dpo-lr", type=float, default=1e-4)
    p.add_argument("--dpo-beta", type=float, default=0.10)
    p.add_argument("--dpo-kl-weight", type=float, default=0.10)
    p.add_argument("--dpo-novelty-alpha", type=float, default=0.50)
    p.add_argument("--dpo-skip-dt-ratio", type=float, default=0.40)
    p.add_argument("--dpo-logit-scale-anchor-weight", type=float, default=0.10)
    p.add_argument("--dpo-max-logit-scale-drift", type=float, default=0.25)
    p.add_argument("--dpo-eval-every", type=int, default=250)
    p.add_argument("--dpo-ref-ckpt", type=str, default=None)
    p.add_argument("--dry-run", action="store_true", help="CPU-only plan & schema validation (0 GPU, 0 HF).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    wcfg = P9WorkerConfig(
        preset=args.preset,
        v22_all_heads=bool(args.v22_all_heads),
        acoustic_mrl_dim=args.acoustic_mrl_dim,
        cf_mode=args.cf_mode,
        cf_dim=args.cf_dim,
        cf_dropout_prob=float(args.cf_dropout_prob),
        shard_dir=args.shard_dir,
        catalog_audio_path=args.catalog_audio_path,
        catalog_name=args.catalog_name,
        work_dir=args.work_dir,
        batch_size=int(args.batch_size),
        hist_len=int(args.hist_len),
        n_candidates=int(args.n_candidates),
        steps=int(args.steps),
        warmup_steps=int(args.warmup_steps),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        grad_accum_steps=int(args.grad_accum_steps),
        use_bf16=bool(args.use_bf16),
        use_compile=bool(args.use_compile),
        compile_mode=args.compile_mode,
        compile_backend=args.compile_backend,
        max_catalog_size=args.max_catalog_size,
        drop_last=args.drop_last,
        gather_bf16=args.gather_bf16,
        catalog_on_device=args.catalog_on_device,
        catalog_on_device_max_gib=float(args.catalog_on_device_max_gib),
        nan_check_every=int(args.nan_check_every),
        ema_decay=float(args.ema_decay),
        eval_every=int(args.eval_every),
        eval_max_batches=int(args.eval_max_batches),
        ckpt_every=int(args.ckpt_every),
        log_every=int(args.log_every),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
        run_preflight=bool(args.run_preflight),
        preflight_seconds=float(args.preflight_seconds),
        min_mfu_pct=float(args.min_mfu_pct),
        hf_repo=args.hf_repo,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        push_hf=bool(args.push_hf),
        resume_from=args.resume_from,
        device=args.device,
        enable_dpo=bool(args.enable_dpo),
        dpo_only=bool(args.dpo_only),
        dpo_use_ema_init=bool(args.dpo_use_ema_init),
        dpo_steps=int(args.dpo_steps),
        dpo_warmup_steps=int(args.dpo_warmup_steps),
        dpo_lr=float(args.dpo_lr),
        dpo_beta=float(args.dpo_beta),
        dpo_kl_weight=float(args.dpo_kl_weight),
        dpo_novelty_alpha=float(args.dpo_novelty_alpha),
        dpo_skip_dt_ratio=float(args.dpo_skip_dt_ratio),
        dpo_logit_scale_anchor_weight=float(args.dpo_logit_scale_anchor_weight),
        dpo_max_logit_scale_drift=float(args.dpo_max_logit_scale_drift),
        dpo_eval_every=int(args.dpo_eval_every),
        dpo_ref_ckpt=args.dpo_ref_ckpt,
    )
    out = run_p9_worker(wcfg, dry_run=bool(args.dry_run))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
