"""shared frozen-encoder code. runs identically on a colab gpu (one-time bulk run) and on the local
machine (daily upkeep for a handful of new previews, rocm or cpu).

deliberately self-contained (numpy / torch / soundfile + the two model packages only, no imports from
eigenrhythm) so the bulk driver can ship this single file to a fresh vm.

per 15 s section we cache, in fp16:
  omar  (G=3, 1024)  OMAR-RQ layer-group summaries: mean over time of each layer, then mean over the
                     layers of each group (early = timbre/transients, mid = rhythm/harmony,
                     late = structure/vibe). the taste head learns a softmax fusion over the groups.
  mulan (512,)       MuQ-MuLan audio embedding in the joint music-text space (mean of two 10 s
                     windows 0-10 s and 5-15 s), which keeps zero-shot text-to-music search possible.
because these are cached once, the backbones never need fine-tuning and the catalogue never needs
re-embedding: all learning happens in the small head."""

from __future__ import annotations

import contextlib
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

SR = 24000
CHUNK_S = 15
OMAR_DEFAULT = "mtg-upf/omar-rq-multifeature-25hz-fsq"
MULAN_DEFAULT = "OpenMuQ/MuQ-MuLan-large"
GROUPS_DEFAULT = [[0, 7], [8, 15], [16, 23]]
OMAR_TARGET_RMS_DB = -16.0


def rms_normalize_chunks(
    wav: torch.Tensor,
    *,
    target_db: float = OMAR_TARGET_RMS_DB,
    min_rms: float = 1e-4,
    knee: float = 0.85,
) -> torch.Tensor:
    """Single-pass RMS normalization to `target_db` with smooth C1 tanh soft-clipping to (-1, 1)."""
    x = wav.float()
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    target_rms = float(10.0 ** (target_db / 20.0))
    active = rms >= float(min_rms)
    gain = torch.where(active, target_rms / rms.clamp(min=float(min_rms)), torch.zeros_like(rms))
    y = x * gain
    k = float(knee)
    headroom = max(1.0 - k, 1e-4)
    ay = y.abs()
    clipped = torch.sign(y) * (k + headroom * torch.tanh((ay - k) / headroom))
    y = torch.where(ay > k, clipped, y)
    return torch.where(active, y, torch.zeros_like(y)).to(wav.dtype)


def _autocast(device: str, amp: str):
    if not device.startswith("cuda") or amp == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _save_npz_atomic(path: str | Path, **arrays) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".tmp_{p.name}")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, p)


def load_chunk(path: str, n: int = SR * CHUNK_S) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y[:, 0] if y.shape[1] == 1 else y.mean(axis=1)
    if sr != SR:
        import torchaudio.functional as F
        y = F.resample(torch.from_numpy(y), sr, SR).numpy()
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return np.ascontiguousarray(y[:n], dtype=np.float32)


class OmarEncoder:
    def __init__(self, model_id: str = OMAR_DEFAULT, groups=None, device: str = "cpu", amp: str = "fp32",
                 dora_path: str | Path | None = None, rms_norm_omar: bool = True,
                 target_rms_db: float = OMAR_TARGET_RMS_DB):
        from omar_rq import get_model
        self.device = device
        self.amp = amp if device.startswith("cuda") else "fp32"
        self.rms_norm_omar = bool(rms_norm_omar)
        self.target_rms_db = float(target_rms_db)
        self.model = get_model(model_id=model_id, device=device).eval()
        self.dora_info = None
        if dora_path:
            try:
                from eigenrhythm.model.dora import load_dora_adapter
            except ImportError:
                from dora import load_dora_adapter  # standalone colab fallback
            self.dora_info = load_dora_adapter(self.model, dora_path, merge=True)
            self.model.to(device).eval()
        self.groups = [tuple(g) for g in (groups or GROUPS_DEFAULT)]
        self.layers = sorted({l for a, b in self.groups for l in range(a, b + 1)})

    def _pool_groups_temporal(self, h: torch.Tensor, temporal_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """h (L, B, T, C) -> (pooled (B, G, C), temporal (B, K, G, C))."""
        h = h.float()
        idx = {l: i for i, l in enumerate(self.layers)}
        # pool layers into G depth groups first: (B, G, T, C)
        g_seq = torch.stack([h[[idx[l] for l in range(a, b + 1)]].mean(0) for a, b in self.groups], dim=1)
        pooled = g_seq.mean(dim=2)  # (B, G, C)
        if temporal_k <= 1:
            return pooled, pooled.unsqueeze(1)
        # split T frames uniformly into K sub-chunk temporal segments (no dropped frames)
        segs = torch.tensor_split(g_seq, temporal_k, dim=2)
        temporal = torch.stack([s.mean(dim=2) for s in segs], dim=1)  # (B, K, G, C)
        return pooled, temporal

    @torch.inference_mode()
    def extract_with_temporal(
        self,
        wav: torch.Tensor,
        temporal_k: int = 6,
        *,
        already_normalized: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wav (B, T) at 24 kHz -> (pooled (B, G, C), temporal (B, K, G, C)) float32."""
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        if self.rms_norm_omar and not already_normalized:
            wav = rms_normalize_chunks(wav, target_db=self.target_rms_db)
        with _autocast(self.device, self.amp):
            h = self.model.extract_embeddings(wav, layers=set(self.layers))
        return self._pool_groups_temporal(h, temporal_k)

    @torch.inference_mode()
    def __call__(self, wav: torch.Tensor, *, already_normalized: bool = False) -> torch.Tensor:
        """wav (B, T) at 24 kHz -> (B, G, C) float32."""
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        if self.rms_norm_omar and not already_normalized:
            wav = rms_normalize_chunks(wav, target_db=self.target_rms_db)
        with _autocast(self.device, self.amp):
            h = self.model.extract_embeddings(wav, layers=set(self.layers))
        h = h.float().mean(dim=2)  # (L, B, C): time-mean per layer in fp32
        idx = {l: i for i, l in enumerate(self.layers)}
        return torch.stack([h[[idx[l] for l in range(a, b + 1)]].mean(0) for a, b in self.groups], dim=1)


class MulanEncoder:
    def __init__(self, model_id: str = MULAN_DEFAULT, device: str = "cpu", amp: str = "fp32"):
        from muq import MuQMuLan
        self.device = device
        self.amp = amp if device.startswith("cuda") else "fp32"
        self.model = MuQMuLan.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def audio(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, 15 s) -> (B, 512): unit-normalized mean of the 0-10 s and 5-15 s window latents."""
        n10 = SR * 10
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        # run the two 10 s windows sequentially at batch B instead of 2*B to halve peak VRAM
        with _autocast(self.device, self.amp):
            lat1 = self.model.mulan_module.get_audio_latents(wav[:, :n10]).float()
            lat2 = self.model.mulan_module.get_audio_latents(wav[:, -n10:]).float()
        return torch.nn.functional.normalize(lat1 + lat2, dim=-1, eps=1e-8)

    @torch.inference_mode()
    def text(self, texts: list[str]) -> torch.Tensor:
        return self.model(texts=texts).float()


def _run_chunked(fn, x: torch.Tensor, state: dict):
    """run one encoder; on cuda OOM halve and remember max_b so we never OOM twice."""
    n = x.shape[0]
    max_b = state["max_b"]
    if n > max_b:
        parts = [_run_chunked(fn, x[i:i + max_b], state) for i in range(0, n, max_b)]
        if isinstance(parts[0], tuple):
            return tuple(torch.cat([p[k] for p in parts], dim=0) for k in range(len(parts[0])))
        return torch.cat(parts, dim=0)
    try:
        out = fn(x)
        if isinstance(out, tuple):
            return tuple(t.cpu() for t in out)
        return out.cpu()
    except torch.OutOfMemoryError:
        if n <= 1:
            raise
        torch.cuda.empty_cache()
        h = n // 2
        state["max_b"] = min(state["max_b"], h)
        print(f"[encoders] cuda OOM at batch={n}, stepping down max_b={state['max_b']}", flush=True)
        a = _run_chunked(fn, x[:h], state)
        b = _run_chunked(fn, x[h:], state)
        if isinstance(a, tuple):
            return tuple(torch.cat([a[k], b[k]], dim=0) for k in range(len(a)))
        return torch.cat([a, b], dim=0)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1, a.shape[-1])
    bf = b.float().reshape(-1, b.shape[-1])
    c = torch.nn.functional.cosine_similarity(af, bf, dim=-1)
    return float(c.mean().item())


def verify_amp(omar: OmarEncoder, mulan: MulanEncoder, wav: torch.Tensor, want_amp: str) -> dict:
    """test requested amp mode against fp32 on a small smoke batch; fall back cleanly if non-finite or drift."""
    info = {}
    if not omar.device.startswith("cuda") or want_amp == "fp32":
        omar.amp = "fp32"
        mulan.amp = "fp32"
        return {"omar_amp": "fp32", "mulan_amp": "fp32"}
    candidates = [want_amp]
    if want_amp == "fp16" and torch.cuda.is_bf16_supported():
        candidates.append("bf16")
    candidates.append("fp32")
    wav_g = wav.to(omar.device)
    for name, enc, fn in (("omar", omar, lambda w: omar(w)), ("mulan", mulan, lambda w: mulan.audio(w))):
        enc.amp = "fp32"
        ref = fn(wav_g).cpu()
        chosen, cos = "fp32", 1.0
        for mode in candidates:
            if mode == "fp32":
                chosen, cos = "fp32", 1.0
                break
            enc.amp = mode
            try:
                out = fn(wav_g).cpu()
                if torch.isfinite(out).all():
                    c = _cosine_sim(out, ref)
                    if c >= 0.995:
                        chosen, cos = mode, c
                        break
                    print(f"[encoders] {name} {mode} cosine={c:.5f} < 0.995, trying fallback", flush=True)
                else:
                    print(f"[encoders] {name} {mode} produced non-finite values, trying fallback", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[encoders] {name} {mode} error ({e}), trying fallback", flush=True)
        enc.amp = chosen
        info[f"{name}_amp"] = chosen
        info[f"{name}_cos"] = round(cos, 6)
    torch.cuda.empty_cache()
    return info


def embed_manifest(manifest: list[dict], chunks_root: str, out_path: str, *, omar_id: str = OMAR_DEFAULT,
                   groups=None, mulan_id: str = MULAN_DEFAULT, device: str | None = None, batch: int = 32,
                   log_every: int = 10, encoders: tuple | None = None, amp: str = "fp32",
                   ckpt_dir: str | None = None, ckpt_every: int = 0, part: str = "part",
                   dora_path: str | Path | None = None, temporal_k: int = 0,
                   run_mulan: bool = True) -> dict:
    """manifest: [{"key": "track:12", "chunks": ["t000012_0.opus", ...3]}]. writes an npz with
    keys (N,), omar (N, 3, G, 1024) fp16, mulan (N, 3, 512) fp16 (when run_mulan=True),
    and omar_temporal (N, 3, K, G, 1024) fp16 (when temporal_k > 1)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    t0 = time.time()
    if encoders is None:
        omar = OmarEncoder(omar_id, groups, device, amp=amp, dora_path=dora_path)
        mulan = MulanEncoder(mulan_id, device, amp=amp) if run_mulan else None
    else:
        omar, mulan = encoders
    mu_amp = mulan.amp if mulan is not None else "skipped"
    print(f"[encoders] ready on {device} (omar={omar.amp}, mulan={mu_amp}, temporal_k={temporal_k}, "
          f"dora={bool(omar.dora_info)}) in {time.time() - t0:.1f}s", flush=True)
    items = [m for m in manifest if len(m["chunks"]) == 3]
    keys, om, om_t, mu = [], [], [], []
    s_keys, s_om, s_omt, s_mu = [], [], [], []
    slice_idx = 0
    per_batch = max(1, batch // 3)
    workers = min(16, max(4, (os.cpu_count() or 4)))
    om_state = {"max_b": per_batch * 3}
    mu_state = {"max_b": per_batch * 3}
    meta = json.dumps({"omar": omar_id, "groups": groups or GROUPS_DEFAULT, "mulan": mulan_id,
                       "dora": str(dora_path) if dora_path else None, "temporal_k": int(temporal_k),
                       "run_mulan": bool(run_mulan), "rms_norm_omar": bool(getattr(omar, "rms_norm_omar", True)),
                       "device": device, "omar_amp": omar.amp, "mulan_amp": mu_amp, "time": time.time()})

    def load_item(m):
        return np.stack([load_chunk(os.path.join(chunks_root, c)) for c in m["chunks"]])

    def flush_ckpt():
        nonlocal slice_idx, s_keys, s_om, s_omt, s_mu
        if not ckpt_dir or not s_keys:
            return
        om_arr = np.concatenate(s_om)
        if not np.isfinite(om_arr).all():
            raise RuntimeError(f"non-finite omar embeddings in {part} slice {slice_idx}")
        payload = {"keys": np.array(s_keys), "omar": om_arr, "meta": meta}
        if run_mulan and s_mu:
            mu_arr = np.concatenate(s_mu)
            if not np.isfinite(mu_arr).all():
                raise RuntimeError(f"non-finite mulan embeddings in {part} slice {slice_idx}")
            payload["mulan"] = mu_arr
        if temporal_k > 1 and s_omt:
            omt_arr = np.concatenate(s_omt)
            if not np.isfinite(omt_arr).all():
                raise RuntimeError(f"non-finite temporal embeddings in {part} slice {slice_idx}")
            payload["omar_temporal"] = omt_arr
        cp = Path(ckpt_dir) / f"ckpt_{part}_{slice_idx:04d}.npz"
        _save_npz_atomic(cp, **payload)
        print(f"[encoders] saved checkpoint {cp.name} ({len(s_keys)} items)", flush=True)
        slice_idx += 1
        s_keys, s_om, s_omt, s_mu = [], [], [], []

    t_loop = time.time()
    pool = ThreadPoolExecutor(workers)
    try:
        prefetch = min(len(items), max(per_batch * 4, workers * 2))
        futs: list = [pool.submit(load_item, items[i]) for i in range(prefetch)]
        next_sub = prefetch
        bi = 0
        for start in range(0, len(items), per_batch):
            end = min(len(items), start + per_batch)
            b = items[start:end]
            wav = np.concatenate([futs[i].result() for i in range(start, end)], axis=0)
            for i in range(start, end):
                futs[i] = None
            target_sub = min(len(items), end + prefetch)
            while next_sub < target_sub:
                futs.append(pool.submit(load_item, items[next_sub]))
                next_sub += 1
            x = torch.from_numpy(wav)  # (B*3, T): 3 consecutive sections per item
            if is_cuda:
                x = x.pin_memory().to(device, non_blocking=True)
            if temporal_k > 1:
                o, ot = _run_chunked(lambda w: omar.extract_with_temporal(w, temporal_k=temporal_k), x, om_state)
            else:
                o = _run_chunked(omar, x, om_state)
                ot = None
            m = _run_chunked(mulan.audio, x, mu_state) if (run_mulan and mulan is not None) else None
            del x
            o16 = o.view(len(b), 3, o.shape[1], o.shape[2]).numpy().astype(np.float16)
            om.append(o16)
            ot16 = None
            if ot is not None:
                ot16 = ot.view(len(b), 3, temporal_k, ot.shape[2], ot.shape[3]).numpy().astype(np.float16)
                om_t.append(ot16)
            m16 = None
            if m is not None:
                m16 = m.view(len(b), 3, -1).numpy().astype(np.float16)
                mu.append(m16)
            bkeys = [it["key"] for it in b]
            keys += bkeys
            if ckpt_dir and ckpt_every > 0:
                s_om.append(o16)
                if ot16 is not None:
                    s_omt.append(ot16)
                if m16 is not None:
                    s_mu.append(m16)
                s_keys += bkeys
                if len(s_keys) >= ckpt_every:
                    flush_ckpt()
            if bi % log_every == 0 or end == len(items):
                done = len(keys)
                rate = done / max(time.time() - t_loop, 1e-6)
                print(f"[encoders] {part} {done}/{len(items)} items  {rate:.1f} items/s "
                      f"(max_b om={om_state['max_b']} mu={mu_state['max_b']})", flush=True)
            bi += 1
        flush_ckpt()
    finally:
        pool.shutdown(wait=True)

    n_g = len(groups or GROUPS_DEFAULT)
    om_all = np.concatenate(om) if om else np.zeros((0, 3, n_g, 1024), np.float16)
    if len(keys) and not np.isfinite(om_all).all():
        raise RuntimeError(f"non-finite omar embeddings in {part}")
    payload = {"keys": np.array(keys), "omar": om_all, "meta": meta}
    if run_mulan:
        mu_all = np.concatenate(mu) if mu else np.zeros((0, 3, 512), np.float16)
        if len(keys) and not np.isfinite(mu_all).all():
            raise RuntimeError(f"non-finite mulan embeddings in {part}")
        payload["mulan"] = mu_all
    if temporal_k > 1:
        omt_all = np.concatenate(om_t) if om_t else np.zeros((0, 3, temporal_k, n_g, 1024), np.float16)
        if len(keys) and not np.isfinite(omt_all).all():
            raise RuntimeError(f"non-finite temporal embeddings in {part}")
        payload["omar_temporal"] = omt_all
    _save_npz_atomic(out_path, **payload)
    return {"items": len(keys), "seconds": round(time.time() - t0, 1), "out": out_path,
            "omar_amp": omar.amp, "mulan_amp": mu_amp, "temporal_k": int(temporal_k)}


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
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--smoke", help="optional smoke manifest json to verify fp16 vs fp32 before bulk run")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--texts", help="optional json list of texts to embed with the MuLan text tower")
    ap.add_argument("--dora", help="optional standalone OMAR-RQ DoRA adapter (.pt) to merge before embedding")
    ap.add_argument("--temporal-k", type=int, default=0, help="sub-chunk temporal tokens per 15s chunk (e.g. 6)")
    a = ap.parse_args()
    groups = json.loads(a.groups)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    t_init = time.time()
    om = OmarEncoder(a.omar, groups, dev, amp=a.amp, dora_path=a.dora)
    mu = MulanEncoder(a.mulan, dev, amp=a.amp)
    print(f"[encoders] models loaded on {dev} in {time.time() - t_init:.1f}s", flush=True)
    if a.smoke:
        sm = json.loads(Path(a.smoke).read_text())
        sm_items = next(iter(sm.values()))
        wav = np.concatenate([np.stack([load_chunk(os.path.join(a.chunks, c)) for c in it["chunks"]])
                              for it in sm_items], axis=0)
        amp_info = verify_amp(om, mu, torch.from_numpy(wav), a.amp)
        sm_out = os.path.join(os.path.dirname(os.path.abspath(a.out)), "smoke.npz")
        embed_manifest(sm_items, a.chunks, sm_out, omar_id=a.omar, groups=groups, mulan_id=a.mulan,
                       batch=12, encoders=(om, mu), part="smoke", temporal_k=a.temporal_k)
        d = np.load(sm_out)
        t_sh = d["omar_temporal"].shape if "omar_temporal" in d.files else None
        print(f"SMOKE omar={d['omar'].shape} temporal={t_sh} mulan={d['mulan'].shape} amp={json.dumps(amp_info)}", flush=True)
        if a.smoke_only:
            print("[encoders] SMOKE ONLY DONE", flush=True)
            raise SystemExit(0)
    if a.texts:
        texts = json.loads(Path(a.texts).read_text())
        emb = mu.text(texts).cpu().numpy()
        if not np.isfinite(emb).all():
            raise RuntimeError("non-finite text embeddings")
        _save_npz_atomic(os.path.join(a.out, "texts.npz"), texts=np.array(texts), emb=emb)
        print(f"[encoders] saved texts.npz ({len(texts)} texts, {emb.shape})", flush=True)
    man = json.loads(Path(a.manifest).read_text())
    for part, items in man.items():
        if not items:
            continue
        need_mulan = (part != "temporal_only")
        r = embed_manifest(items, a.chunks, os.path.join(a.out, f"{part}.npz"), omar_id=a.omar,
                           groups=groups, mulan_id=a.mulan, batch=a.batch, encoders=(om, mu),
                           ckpt_dir=a.out if a.ckpt_every > 0 else None, ckpt_every=a.ckpt_every, part=part,
                           temporal_k=a.temporal_k, run_mulan=need_mulan)
        print("[encoders] done", part, r, flush=True)
    print("[encoders] ALL DONE", flush=True)
