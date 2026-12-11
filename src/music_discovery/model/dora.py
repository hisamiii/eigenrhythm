"""Weight-Decomposed Low-Rank Adaptation (DoRA) for OMAR-RQ top conformer layers.

Self-contained (torch / math / pathlib only, no internal music_discovery imports) so
colab_dora.py can upload this single file straight to a remote GPU VM alongside encoders.py.

Exact DoRA reparameterization (Liu et al., ICML 2024):
    V  = W_0 + (alpha / r) * (B @ A)
    W' = m * V / ||V||_row
where each output row j has its own learned scalar magnitude m_j initialized to ||W_{0,j,:}||_2
and B is zero-initialized so the adapted layer equals the frozen base layer identically at step 0.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

DORA_FORMAT = "mdisc_omar_dora_v1"
DEFAULT_TARGETS = (
    "attention.qkv",
    "attention.proj",
    "ff1.module.1",
    "ff1.module.4",
    "ff2.module.1",
    "ff2.module.4",
)


class DoRALinear(nn.Module):
    """Drop-in DoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.1,
                 eps: float = 1e-8):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"DoRA rank must be positive, got {rank}")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.eps = float(eps)
        self.enabled = True

        # keep frozen base weight & optional bias
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dev = base.weight.device
        dt = torch.float32
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        with torch.no_grad():
            col_norm = base.weight.detach().float().norm(p=2, dim=1)
        self.magnitude = nn.Parameter(col_norm.to(device=dev, dtype=dt))
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def merged_weight(self) -> torch.Tensor:
        """exact merged DoRA weight matrix W' = m * (W_0 + scale * B @ A) / ||W_0 + scale * B @ A||_row."""
        w0 = self.base.weight.float()
        v = w0 + self.delta_weight()
        denom = v.norm(p=2, dim=1, keepdim=True).clamp_min(self.eps)
        w_prime = (self.magnitude.unsqueeze(1) / denom) * v
        return w_prime.to(dtype=self.base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        if not self.training or isinstance(self.dropout, nn.Identity):
            w_eff = self.merged_weight().to(dtype=x.dtype)
            bias = self.base.bias.to(dtype=x.dtype) if self.base.bias is not None else None
            return F.linear(x, w_eff, bias)
        # training with dropout on the low-rank branch; exact match to merged_weight when dropout=0
        w0 = self.base.weight.float()
        v = w0 + self.delta_weight()
        denom = v.norm(p=2, dim=1, keepdim=True).clamp_min(self.eps)
        mag_scale = (self.magnitude.unsqueeze(1) / denom).squeeze(1).to(dtype=x.dtype)
        base_out = F.linear(x, self.base.weight.to(dtype=x.dtype), None)
        lora_h = F.linear(self.dropout(x), self.lora_A.to(dtype=x.dtype), None)
        lora_out = F.linear(lora_h, self.lora_B.to(dtype=x.dtype), None) * self.scaling
        out = (base_out + lora_out) * mag_scale
        if self.base.bias is not None:
            out = out + self.base.bias.to(dtype=x.dtype)
        return out

    def to_merged_linear(self) -> nn.Linear:
        """return a plain nn.Linear with merged DoRA weights (zero runtime overhead)."""
        lin = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None,
                        device=self.base.weight.device, dtype=self.base.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(self.merged_weight())
            if self.base.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def _get_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parent, attr = _get_parent_and_attr(root, dotted)
    if attr.isdigit():
        parent[int(attr)] = mod
    else:
        setattr(parent, attr, mod)


def _conformer_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """locate the conformer layers ModuleList on either an OMAR-RQ MaskingModel or a raw Conformer."""
    if hasattr(model, "net") and hasattr(model.net, "layers"):
        return "net.layers", model.net.layers
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
        return "layers", model.layers
    raise ValueError("could not find conformer layers ModuleList on model")


def freeze_base_model(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def inject_dora(
    model: nn.Module,
    top_layers: int = 6,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.1,
    target_submodules: tuple[str, ...] | None = None,
) -> list[str]:
    """freeze `model` and replace targeted nn.Linear layers in the top `top_layers` conformer blocks
    with trainable DoRALinear adapters. returns the sorted list of adapted module paths."""
    freeze_base_model(model)
    prefix, layers = _conformer_layers(model)
    depth = len(layers)
    n_top = max(1, min(int(top_layers), depth))
    start = depth - n_top
    adapted: list[str] = []

    for idx in range(start, depth):
        block = layers[idx]
        if target_submodules is not None:
            for sub in target_submodules:
                try:
                    parent, attr = _get_parent_and_attr(block, sub)
                    mod = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
                except (AttributeError, IndexError, KeyError):
                    continue
                if isinstance(mod, nn.Linear):
                    full_name = f"{prefix}.{idx}.{sub}"
                    _set_submodule(block, sub, DoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
                    adapted.append(full_name)
        else:
            # adapt every nn.Linear inside the top conformer blocks
            linear_paths = [name for name, mod in block.named_modules() if isinstance(mod, nn.Linear)]
            for sub in linear_paths:
                parent, attr = _get_parent_and_attr(block, sub)
                mod = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
                full_name = f"{prefix}.{idx}.{sub}"
                _set_submodule(block, sub, DoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
                adapted.append(full_name)

    if not adapted:
        raise RuntimeError(f"no nn.Linear modules found in top {n_top} conformer layers")
    return sorted(adapted)


def dora_modules(model: nn.Module) -> dict[str, DoRALinear]:
    return {name: mod for name, mod in model.named_modules() if isinstance(mod, DoRALinear)}


def dora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for mod in dora_modules(model).values():
        params.extend([mod.lora_A, mod.lora_B, mod.magnitude])
    return params


def set_dora_enabled(model: nn.Module, enabled: bool) -> None:
    for mod in dora_modules(model).values():
        mod.enabled = bool(enabled)


def set_dora_train_mode(model: nn.Module, training: bool = True) -> None:
    """keep the frozen base model (including ConvBlock BatchNorm1d) in eval() mode while toggling
    DoRA dropout on/off cleanly."""
    model.eval()
    for mod in dora_modules(model).values():
        mod.train(training)
        mod.base.eval()


def merge_dora(model: nn.Module) -> int:
    """permanently merge every DoRALinear into plain nn.Linear layers (zero inference overhead)."""
    mods = list(dora_modules(model).items())
    for name, mod in mods:
        _set_submodule(model, name, mod.to_merged_linear())
    return len(mods)


def dora_state_dict(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    for name, mod in dora_modules(model).items():
        out[name] = {
            "A": mod.lora_A.detach().cpu().float(),
            "B": mod.lora_B.detach().cpu().float(),
            "m": mod.magnitude.detach().cpu().float(),
        }
    return out


def save_dora_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    config: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """save compact standalone DoRA adapter weights (~5-15 MB) without duplicating base weights."""
    mods = dora_modules(model)
    if not mods:
        raise RuntimeError("model has no DoRALinear modules to save")
    first = next(iter(mods.values()))
    cfg_d = {
        "rank": first.rank,
        "alpha": first.alpha,
        "dropout": float(first.dropout.p) if isinstance(first.dropout, nn.Dropout) else 0.0,
        "n_modules": len(mods),
        "module_names": sorted(mods.keys()),
        **(config or {}),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": DORA_FORMAT,
        "config": cfg_d,
        "meta": meta or {},
        "weights": dora_state_dict(model),
    }
    torch.save(payload, p)
    return p


def load_dora_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    merge: bool = False,
) -> dict[str, Any]:
    """load a saved standalone DoRA adapter onto a frozen OMAR-RQ model (optionally merging weights)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != DORA_FORMAT:
        raise ValueError(f"unsupported DoRA adapter format: {ck.get('format')!r}")
    cfg = ck["config"]
    weights: dict[str, dict[str, torch.Tensor]] = ck["weights"]
    freeze_base_model(model)

    existing = dora_modules(model)
    for name, tensors in weights.items():
        if name in existing:
            mod = existing[name]
        else:
            parent, attr = _get_parent_and_attr(model, name)
            base = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"expected nn.Linear at {name}, got {type(base).__name__}")
            mod = DoRALinear(base, rank=int(cfg["rank"]), alpha=float(cfg["alpha"]),
                             dropout=float(cfg.get("dropout", 0.0)))
            _set_submodule(model, name, mod)
        dev = mod.base.weight.device
        with torch.no_grad():
            mod.lora_A.copy_(tensors["A"].to(device=dev, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(tensors["B"].to(device=dev, dtype=mod.lora_B.dtype))
            mod.magnitude.copy_(tensors["m"].to(device=dev, dtype=mod.magnitude.dtype))

    if merge:
        merge_dora(model)
    else:
        set_dora_train_mode(model, False)
    return {"config": cfg, "meta": ck.get("meta", {}), "merged": merge, "n_modules": len(weights)}
