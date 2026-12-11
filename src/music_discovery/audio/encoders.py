"""shared frozen-encoder code. runs identically on a colab gpu (one-time bulk run) and on the local
machine (daily upkeep for a handful of new previews, rocm or cpu).

deliberately self-contained (numpy / torch / soundfile + the two model packages only, no imports from
music_discovery) so the bulk driver can ship this single file to a fresh vm.

per 15 s section we cache, in fp16:
  omar  (G=3, 1024)  OMAR-RQ layer-group summaries: mean over time of each layer, then mean over the
                     layers of each group (early = timbre/transients, mid = rhythm/harmony,
                     late = structure/vibe). the taste head learns a softmax fusion over the groups.
  mulan (512,)       MuQ-MuLan audio embedding in the joint music-text space (mean of two 10 s
                     windows 0-10 s and 5-15 s), which keeps zero-shot text-to-music search possible.
because these are cached once, the backbones never need fine-tuning and the catalogue never needs
re-embedding: all learning happens in the small head."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

SR = 24000
CHUNK_S = 15
OMAR_DEFAULT = "mtg-upf/omar-rq-multifeature-25hz-fsq"
MULAN_DEFAULT = "OpenMuQ/MuQ-MuLan-large"
GROUPS_DEFAULT = [[0, 7], [8, 15], [16, 23]]


def load_chunk(path: str, n: int = SR * CHUNK_S) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import torchaudio.functional as F
        y = F.resample(torch.from_numpy(y), sr, SR).numpy()
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n]


class OmarEncoder:
    def __init__(self, model_id: str = OMAR_DEFAULT, groups=None, device: str = "cpu"):
        from omar_rq import get_model
        self.device = device
        self.model = get_model(model_id=model_id, device=device).eval()
        self.groups = [tuple(g) for g in (groups or GROUPS_DEFAULT)]
        self.layers = sorted({l for a, b in self.groups for l in range(a, b + 1)})

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, T) at 24 kHz -> (B, G, C) float32."""
        wav = wav.to(self.device)
        # fp32 everywhere so colab-embedded and locally-embedded items live in the same numeric space
        h = self.model.extract_embeddings(wav, layers=set(self.layers))
        h = h.float().mean(dim=2)  # (L, B, C): time-mean per layer (layers come back in ascending order)
        idx = {l: i for i, l in enumerate(self.layers)}
        return torch.stack([h[[idx[l] for l in range(a, b + 1)]].mean(0) for a, b in self.groups], dim=1)


class MulanEncoder:
    def __init__(self, model_id: str = MULAN_DEFAULT, device: str = "cpu"):
        from muq import MuQMuLan
        self.device = device
        self.model = MuQMuLan.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def audio(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, 15 s) -> (B, 512): mean of the 0-10 s and 5-15 s window latents."""
        n10 = SR * 10
        clips = torch.cat([wav[:, :n10], wav[:, -n10:]], dim=0).to(self.device)
        lat = self.model.mulan_module.get_audio_latents(clips).float()
        b = wav.shape[0]
        return (lat[:b] + lat[b:]) / 2

    @torch.no_grad()
    def text(self, texts: list[str]) -> torch.Tensor:
        return self.model(texts=texts).float()


def embed_manifest(manifest: list[dict], chunks_root: str, out_path: str, *, omar_id: str = OMAR_DEFAULT,
                   groups=None, mulan_id: str = MULAN_DEFAULT, device: str | None = None, batch: int = 32,
                   log_every: int = 20, encoders: tuple | None = None) -> dict:
    """manifest: [{"key": "track:12", "chunks": ["t000012_0.opus", ...3]}]. writes an npz with
    keys (N,), omar (N, 3, G, 1024) fp16, mulan (N, 3, 512) fp16."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if encoders is None:
        omar = OmarEncoder(omar_id, groups, device)
        mulan = MulanEncoder(mulan_id, device)
    else:
        omar, mulan = encoders
    print(f"[encoders] loaded on {device} in {time.time() - t0:.0f}s", flush=True)
    items = [m for m in manifest if len(m["chunks"]) == 3]
    keys, om, mu = [], [], []
    per_batch = max(1, batch // 3)
    pool = ThreadPoolExecutor(max(4, (os.cpu_count() or 4)))

    def load_item(m):
        return np.stack([load_chunk(os.path.join(chunks_root, c)) for c in m["chunks"]])

    batches = [items[i:i + per_batch] for i in range(0, len(items), per_batch)]
    load_batch = lambda b: np.concatenate([load_item(m) for m in b])  # noqa: E731
    window = 6  # bounded prefetch: never hold more than a few decoded batches in RAM
    futs = [pool.submit(load_batch, b) for b in batches[:window]]
    for bi, b in enumerate(batches):
        wav = futs[bi].result()
        futs[bi] = None
        if bi + window < len(batches):
            futs.append(pool.submit(load_batch, batches[bi + window]))
        x = torch.from_numpy(wav)  # (B*3, T): 3 consecutive sections per item
        o = omar(x)
        m = mulan.audio(x)
        om.append(o.view(len(b), 3, o.shape[1], o.shape[2]).cpu().numpy().astype(np.float16))
        mu.append(m.view(len(b), 3, -1).cpu().numpy().astype(np.float16))
        keys += [it["key"] for it in b]
        if bi % log_every == 0:
            done = len(keys)
            rate = done / max(time.time() - t0, 1e-6)
            print(f"[encoders] {done}/{len(items)} items  {rate:.1f} items/s", flush=True)
    out = {"keys": np.array(keys), "omar": np.concatenate(om) if om else np.zeros((0, 3, 3, 1024), np.float16),
           "mulan": np.concatenate(mu) if mu else np.zeros((0, 3, 512), np.float16)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out, meta=json.dumps({"omar": omar_id, "groups": groups or GROUPS_DEFAULT,
                                               "mulan": mulan_id, "device": device, "time": time.time()}))
    return {"items": len(keys), "seconds": round(time.time() - t0, 1), "out": out_path}


def embed_texts(texts: list[str], mulan_id: str = MULAN_DEFAULT, device: str | None = None,
                encoder: MulanEncoder | None = None) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = encoder or MulanEncoder(mulan_id, device)
    return enc.text(texts).cpu().numpy()


if __name__ == "__main__":  # bulk entry point used on the colab vm
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omar", default=OMAR_DEFAULT)
    ap.add_argument("--mulan", default=MULAN_DEFAULT)
    ap.add_argument("--groups", default=json.dumps(GROUPS_DEFAULT))
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--texts", help="optional json list of texts to embed with the MuLan text tower")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    om = OmarEncoder(a.omar, json.loads(a.groups), dev)
    mu = MulanEncoder(a.mulan, dev)
    for part, items in man.items():
        r = embed_manifest(items, a.chunks, os.path.join(a.out, f"{part}.npz"), omar_id=a.omar,
                           groups=json.loads(a.groups), mulan_id=a.mulan, batch=a.batch, encoders=(om, mu))
        print("[encoders] done", part, r, flush=True)
    if a.texts:
        texts = json.loads(Path(a.texts).read_text())
        np.savez(os.path.join(a.out, "texts.npz"), texts=np.array(texts), emb=mu.text(texts).cpu().numpy())
    print("[encoders] ALL DONE", flush=True)
