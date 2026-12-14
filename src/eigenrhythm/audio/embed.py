"""local embedding for daily upkeep: anything chunked but not yet in the embedding store gets embedded
with the same encoders.py the bulk colab run used (rocm gpu if torch sees one, else cpu) and saved as
data/embeddings/local_<timestamp>.npz. existing items are never re-embedded."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import torch

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.device import resolve_device

log = logging.getLogger(__name__)


def pending_manifest(cfg: Config, what: str = "all") -> list[dict]:
    from eigenrhythm.model.data import load_store
    store = load_store(cfg.path("paths.embeddings_dir"))
    con = connect(cfg.path("paths.db"))
    rows = con.execute("SELECT item_type, item_id, k, path FROM chunks ORDER BY item_type, item_id, k").fetchall()
    con.close()
    items: dict[str, list[str]] = {}
    for r in rows:
        if what == "library" and r["item_type"] != "track":
            continue
        if what == "candidates" and r["item_type"] != "candidate":
            continue
        items.setdefault(f"{r['item_type']}:{r['item_id']}", []).append(Path(r["path"]).name)
    return [{"key": k, "chunks": v} for k, v in items.items() if len(v) == 3 and not store.has(k)]


def embed_local(cfg: Config, what: str = "all") -> dict:
    from eigenrhythm.audio.encoders import embed_manifest
    from eigenrhythm.model.data import load_store
    man = pending_manifest(cfg, what)
    if not man:
        return {"pending": 0}
    store = load_store(cfg.path("paths.embeddings_dir"))
    has_v2 = bool(store.has_v2)
    temporal_k = 6 if has_v2 else 0
    if has_v2:
        log.warning(
            "embed_local: data/embeddings_v2/ is active; %d new track(s) will receive v1 OMAR+MuLan "
            "(with temporal_k=6) and catalog-mean-imputed dynamics until v2/encoder_v1 extraction runs.",
            len(man),
        )
    dev = resolve_device(cfg.get("model.device", "auto"))
    if dev == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    out = cfg.path("paths.embeddings_dir") / f"local_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    dora_cfg = cfg.get("encoders.omar_dora_adapter", "")
    dora_path = cfg.resolve(dora_cfg) if dora_cfg else None
    if dora_path is not None and not Path(dora_path).exists():
        log.warning("configured encoders.omar_dora_adapter not found at %s; using frozen OMAR-RQ", dora_path)
        dora_path = None
    res = embed_manifest(man, str(cfg.path("paths.chunks_dir")), str(out), omar_id=cfg.get("encoders.omar_model"),
                         groups=cfg.get("encoders.omar_layer_groups"), mulan_id=cfg.get("encoders.mulan_model"),
                         device=dev, batch=12, dora_path=dora_path, temporal_k=temporal_k)
    res["pending"] = len(man)
    res["dora_adapter"] = str(dora_path) if dora_path else None
    res["v2_missing_warning"] = has_v2
    return res
