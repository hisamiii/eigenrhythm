"""config loading. every path and knob lives in config.toml; library code never hardcodes personal paths."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_VAR = "EIGENRHYTHM_CONFIG"
LEGACY_ENV_VAR = "MDISC_CONFIG"


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path
    source: Path | None = None
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        value = self.get(dotted)
        if not value:
            raise KeyError(f"config key {dotted!r} is not set")
        return self.resolve(value)

    def resolve(self, value: str | os.PathLike) -> Path:
        p = Path(os.path.expanduser(str(value)))
        return p if p.is_absolute() else (self.root / p)

    def optional_path(self, dotted: str) -> Path | None:
        value = self.get(dotted)
        return self.resolve(value) if value else None

    def read_secret(self, dotted: str) -> str | None:
        """read a secret from the file named by a *_file key. the value is never logged."""
        p = self.optional_path(dotted)
        if p is None or not p.exists():
            return None
        return p.read_text().strip() or None


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None) -> Config:
    """load config.toml (or $EIGENRHYTHM_CONFIG / $MDISC_CONFIG), layered over config.example.toml defaults."""
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    elif os.environ.get(ENV_VAR):
        candidates.append(Path(os.environ[ENV_VAR]))
    elif os.environ.get(LEGACY_ENV_VAR):
        candidates.append(Path(os.environ[LEGACY_ENV_VAR]))
    else:
        candidates += [Path.cwd() / "config.toml", Path.cwd() / "config.example.toml"]
    for c in candidates:
        if c.exists():
            c = c.resolve()
            raw = tomllib.loads(c.read_text())
            example = c.parent / "config.example.toml"
            if example.exists() and example != c:
                raw = _deep_merge(tomllib.loads(example.read_text()), raw)
            return Config(raw=raw, root=c.parent, source=c)
    return Config(raw={}, root=Path.cwd(), source=None)


def config_from_dict(raw: dict[str, Any], root: str | os.PathLike) -> Config:
    return Config(raw=raw, root=Path(root))
