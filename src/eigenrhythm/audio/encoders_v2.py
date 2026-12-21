"""Frontier v2 frozen-ear extractor: HTDemucs 4-stem separation + OMAR-RQ hierarchical temporal
sub-tokens (K=6) + per-stem OMAR-RQ (skipping silent stems) + 16-dim dynamics & stem balance vector
+ MuQ-MuLan (for new/upgraded items).

Deliberately self-contained (numpy / torch / soundfile / torchaudio + demucs / omar_rq / muq only,
zero imports from eigenrhythm) so the Colab driver can ship this single file to a fresh A100/H100 VM.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

SR = 24000
DEMUCS_SR = 44100
CHUNK_S = 15
STEM_NAMES = ("drums", "bass", "other", "vocals")
DYNAMICS_DIM = 16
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
    """RMS-normalize audio chunks (..., T) to `target_db` with smooth soft-clipping to [-1, 1].

    Silent chunks (`rms < min_rms`) are left strictly zero so silent stems stay zeroed.
    Call AFTER `compute_chunk_dynamics` so raw `mix_db` / `stem_db` remain untouched.
    """
    x = wav.float()
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    target_rms = float(10.0 ** (target_db / 20.0))
    active = rms >= float(min_rms)
    gain = torch.where(active, target_rms / rms.clamp(min=float(min_rms)), torch.zeros_like(rms))
    y = x * gain
    # Smooth C1 soft-clipper above `knee` so loud transients saturate strictly inside (-1, 1)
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
        import torchaudio.functional as AF
        y = AF.resample(torch.from_numpy(y), sr, SR).numpy()
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return np.ascontiguousarray(y[:n], dtype=np.float32)


@torch.inference_mode()
def compute_chunk_dynamics(
    mix_24k: torch.Tensor,
    stems_24k: torch.Tensor,
    sr: int = SR,
    abs_rms_thresh: float = 0.012,
    rel_rms_thresh: float = 0.055,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute free 16-dim dynamics + stem-balance features and boolean stem_active mask.

    Args:
        mix_24k: (B, T) float32 waveform at 24 kHz
        stems_24k: (B, 4, T) float32 waveforms in HTDemucs order (drums, bass, other, vocals)

    Returns:
        dynamics: (B, 16) float32
          [0..3]  stem RMS (dB, clipped to [-60, 0] and scaled to [-1, 0])
          [4..7]  stem energy shares (drums, bass, other, vocals -> [7] is vocal_presence_ratio)
          [8]     mix RMS (dB / 60)
          [9]     crest factor / dynamic range (dB / 30)
          [10]    mean spectral-flux onset density (log1p-scaled)
          [11]    onset peakiness (p90 / (mean + 1e-6), clipped)
          [12]    spectral centroid (normalized 0..1 of Nyquist)
          [13]    spectral rolloff 85% (normalized 0..1 of Nyquist)
          [14]    spectral flatness (0..1)
          [15]    high-frequency (>4 kHz) energy share (0..1)
        stem_active: (B, 4) bool (True when stem exceeds both absolute and relative RMS thresholds)
    """
    mix = mix_24k.float()
    stems = stems_24k.float()
    eps = 1e-8

    mix_rms = torch.sqrt(mix.pow(2).mean(dim=-1) + eps)            # (B,)
    stem_rms = torch.sqrt(stems.pow(2).mean(dim=-1) + eps)         # (B, 4)
    stem_energy = stems.pow(2).mean(dim=-1)                        # (B, 4)
    stem_ratio = stem_energy / (stem_energy.sum(dim=-1, keepdim=True) + eps)  # (B, 4)

    stem_db = (20.0 * torch.log10(stem_rms + eps)).clamp(-60.0, 0.0) / 60.0
    mix_db = (20.0 * torch.log10(mix_rms + eps)).clamp(-60.0, 0.0) / 60.0

    peak = mix.abs().amax(dim=-1)
    crest_db = (20.0 * torch.log10((peak + eps) / (mix_rms + eps))).clamp(0.0, 36.0) / 36.0

    # STFT spectral + onset flux descriptors
    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft, device=mix.device, dtype=mix.dtype)
    spec = torch.stft(mix, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    mag = spec.abs()                                               # (B, F, Frames)
    pwr = mag.pow(2) + eps

    # Spectral flux onset density
    log_mag = torch.log1p(mag * 10.0)
    diff = torch.relu(log_mag[:, :, 1:] - log_mag[:, :, :-1]).mean(dim=1)  # (B, Frames-1)
    flux_mean = torch.log1p(diff.mean(dim=-1))
    flux_p90 = torch.quantile(diff, 0.90, dim=-1) if diff.shape[-1] > 0 else torch.zeros_like(flux_mean)
    flux_peak = (flux_p90 / (diff.mean(dim=-1) + 1e-5)).clamp(0.0, 10.0) / 10.0

    # Spectral centroid, rolloff 85%, flatness, HF (>4kHz) ratio
    # Exclude silent / zero-padded frames from spectral means so padding or pure silence
    # cannot inject uniform-noise eps artifacts ([0.0, 0.85, 0.5, 0.67]).
    frame_pwr_raw = mag.pow(2).sum(dim=1)                          # (B, Frames)
    frame_max_pwr = frame_pwr_raw.amax(dim=-1, keepdim=True)
    active_frames = (frame_pwr_raw > 1e-8) & (frame_pwr_raw > 1e-6 * frame_max_pwr)
    active_f = active_frames.to(mix.dtype)
    active_cnt = active_f.sum(dim=-1)
    has_active = active_cnt > 0.0
    denom_f = active_cnt.clamp(min=1.0)
    zeros_b = torch.zeros_like(mix_rms)

    n_bins = mag.shape[1]
    freqs = torch.linspace(0.0, 1.0, n_bins, device=mix.device, dtype=mix.dtype).view(1, n_bins, 1)
    mag_sum = mag.sum(dim=1, keepdim=True) + eps
    centroid = (mag * freqs).sum(dim=1) / mag_sum.squeeze(1)       # (B, Frames)
    centroid_mean = torch.where(has_active, (centroid * active_f).sum(dim=-1) / denom_f, zeros_b)

    cum_p = torch.cumsum(pwr, dim=1)
    tot_p = cum_p[:, -1:, :] + eps
    roll_mask = (cum_p >= 0.85 * tot_p).float()
    roll_idx = roll_mask.argmax(dim=1).float() / max(n_bins - 1, 1)
    rolloff_mean = torch.where(has_active, (roll_idx * active_f).sum(dim=-1) / denom_f, zeros_b)

    geo = torch.exp(torch.log(pwr).mean(dim=1))
    arith = pwr.mean(dim=1)
    flatness_frame = (geo / (arith + eps)).clamp(0.0, 1.0)
    flatness_mean = torch.where(has_active, (flatness_frame * active_f).sum(dim=-1) / denom_f, zeros_b)

    hf_bin = int(round(4000.0 / (sr / 2.0) * (n_bins - 1)))
    hf_frame = (pwr[:, hf_bin:, :].sum(dim=1) / pwr.sum(dim=1)).clamp(0.0, 1.0)
    hf_share = torch.where(has_active, (hf_frame * active_f).sum(dim=-1) / denom_f, zeros_b)

    dynamics = torch.cat(
        [
            stem_db,                         # 0..3
            stem_ratio,                      # 4..7 (7 = vocal_presence_ratio)
            mix_db.unsqueeze(-1),            # 8
            crest_db.unsqueeze(-1),          # 9
            flux_mean.unsqueeze(-1),         # 10
            flux_peak.unsqueeze(-1),         # 11
            centroid_mean.unsqueeze(-1),     # 12
            rolloff_mean.unsqueeze(-1),      # 13
            flatness_mean.unsqueeze(-1),     # 14
            hf_share.unsqueeze(-1),          # 15
        ],
        dim=-1,
    )
    # Audit3 P0-5: RMS-normalize mix + stems to shared chunk RMS (target 0.1) before stem_active
    # thresholding so quiet acoustic masters (< -22 dBFS) never lose active stems (zero r(mix_db) leak!).
    # Floor at 1e-3 (-60 dBFS, safely above sqrt(eps)=1e-4) so pure digital silence stays all-False.
    silence_floor = 1e-3
    is_non_silent = (mix_rms >= silence_floor) | (stem_rms.amax(dim=-1) >= silence_floor)
    norm_scale = (0.1 / mix_rms.clamp_min(silence_floor)) * is_non_silent.float()
    stem_rms_norm = stem_rms * norm_scale.unsqueeze(-1)
    mix_rms_norm = mix_rms * norm_scale
    stem_active = (
        is_non_silent.unsqueeze(-1)
        & (stem_rms_norm >= abs_rms_thresh * 0.1)
        & (stem_rms_norm >= rel_rms_thresh * (mix_rms_norm.unsqueeze(-1) + eps))
    )
    # Safety: if a NON-SILENT chunk somehow had all stems masked, keep the loudest stem active;
    # pure silence must stay all-False so silence never marks drums=True.
    none_active = (~stem_active.any(dim=-1)) & is_non_silent
    if none_active.any():
        loudest = stem_rms.argmax(dim=-1)
        stem_active[none_active, loudest[none_active]] = True
    return dynamics, stem_active


class StemSeparator:
    """Single-model HTDemucs 4-stem separator (drums, bass, other, vocals) with GPU resampling."""

    def __init__(self, model_name: str = "htdemucs", device: str = "cuda", amp: str = "bf16"):
        from demucs.pretrained import get_model
        import torchaudio.transforms as AT

        self.device = device
        self.amp = amp if device.startswith("cuda") else "fp32"
        bag = get_model(model_name)
        # Single HTDemucs model (4 sources: drums, bass, other, vocals)
        self.model = bag.to(device).eval()
        self.sources = tuple(getattr(bag, "sources", STEM_NAMES))
        self.src_order = [self.sources.index(s) for s in STEM_NAMES]
        self.demucs_sr = int(getattr(bag, "samplerate", DEMUCS_SR))
        self.up = AT.Resample(SR, self.demucs_sr).to(device)
        self.down = AT.Resample(self.demucs_sr, SR).to(device)

    @torch.inference_mode()
    def separate(self, wav_24k: torch.Tensor) -> torch.Tensor:
        """wav_24k (B, T_24k) -> stems_24k (B, 4, T_24k) in STEM_NAMES order."""
        from demucs.apply import apply_model

        B, T = wav_24k.shape
        x = wav_24k.to(self.device, non_blocking=True).float()
        x_44 = self.up(x)                                          # (B, T_44)
        stereo = x_44.unsqueeze(1).expand(-1, 2, -1).contiguous()  # (B, 2, T_44)
        with _autocast(self.device, self.amp):
            stems_44 = apply_model(
                self.model,
                stereo,
                shifts=0,
                split=True,
                overlap=0.25,
                progress=False,
                device=self.device,
            )  # (B, 4, 2, T_44)
        # Reorder to canonical STEM_NAMES, downmix to mono, resample back to 24 kHz
        stems_mono_44 = stems_44[:, self.src_order].float().mean(dim=2)  # (B, 4, T_44)
        stems_24 = self.down(stems_mono_44.reshape(B * 4, -1)).reshape(B, 4, -1)
        if stems_24.shape[-1] < T:
            stems_24 = torch.nn.functional.pad(stems_24, (0, T - stems_24.shape[-1]))
        return stems_24[:, :, :T].contiguous()


class OmarTemporalEncoder:
    """OMAR-RQ encoder extracting both K=6 uniform temporal sub-tokens and pooled depth groups."""

    def __init__(
        self,
        model_id: str = OMAR_DEFAULT,
        groups=None,
        device: str = "cuda",
        amp: str = "fp16",
        rms_norm_omar: bool = True,
        target_rms_db: float = OMAR_TARGET_RMS_DB,
    ):
        from omar_rq import get_model
        self.device = device
        self.amp = amp if device.startswith("cuda") else "fp32"
        self.rms_norm_omar = bool(rms_norm_omar)
        self.target_rms_db = float(target_rms_db)
        self.model = get_model(model_id=model_id, device=device).eval()
        self.groups = [tuple(g) for g in (groups or GROUPS_DEFAULT)]
        self.layers = sorted({l for a, b in self.groups for l in range(a, b + 1)})
        self._lidx = {l: i for i, l in enumerate(self.layers)}

    @torch.inference_mode()
    def extract_mix(
        self,
        wav: torch.Tensor,
        temporal_k: int = 6,
        *,
        already_normalized: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wav (B, T) -> (pooled (B, G, C), temporal (B, K, G, C))."""
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        if self.rms_norm_omar and not already_normalized:
            wav = rms_normalize_chunks(wav, target_db=self.target_rms_db)
        with _autocast(self.device, self.amp):
            h = self.model.extract_embeddings(wav, layers=set(self.layers))
        h = h.float()
        g_seq = torch.stack([h[[self._lidx[l] for l in range(a, b + 1)]].mean(0) for a, b in self.groups], dim=1)
        pooled = g_seq.mean(dim=2)  # (B, G, C)
        segs = torch.tensor_split(g_seq, temporal_k, dim=2)
        temporal = torch.stack([s.mean(dim=2) for s in segs], dim=1)  # (B, K, G, C)
        return pooled, temporal

    @torch.inference_mode()
    def extract_pooled(
        self,
        wav: torch.Tensor,
        *,
        already_normalized: bool = False,
    ) -> torch.Tensor:
        """wav (B, T) -> pooled (B, G, C)."""
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        if self.rms_norm_omar and not already_normalized:
            wav = rms_normalize_chunks(wav, target_db=self.target_rms_db)
        with _autocast(self.device, self.amp):
            h = self.model.extract_embeddings(wav, layers=set(self.layers))
        h = h.float().mean(dim=2)
        return torch.stack([h[[self._lidx[l] for l in range(a, b + 1)]].mean(0) for a, b in self.groups], dim=1)


class MulanEncoder:
    def __init__(self, model_id: str = MULAN_DEFAULT, device: str = "cuda", amp: str = "bf16"):
        from muq import MuQMuLan
        self.device = device
        self.amp = amp if device.startswith("cuda") else "fp32"
        self.model = MuQMuLan.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def audio(self, wav: torch.Tensor) -> torch.Tensor:
        n10 = SR * 10
        if wav.device.type != self.device.split(":")[0]:
            wav = wav.to(self.device, non_blocking=True)
        with _autocast(self.device, self.amp):
            lat1 = self.model.mulan_module.get_audio_latents(wav[:, :n10]).float()
            lat2 = self.model.mulan_module.get_audio_latents(wav[:, -n10:]).float()
        return torch.nn.functional.normalize(lat1 + lat2, dim=-1, eps=1e-8)


def _run_chunked(fn, x: torch.Tensor, state: dict, to_cpu: bool = True):
    n = x.shape[0]
    max_b = state["max_b"]
    if n > max_b:
        parts = [_run_chunked(fn, x[i : i + max_b], state, to_cpu=to_cpu) for i in range(0, n, max_b)]
        if isinstance(parts[0], tuple):
            return tuple(torch.cat([p[k] for p in parts], dim=0) for k in range(len(parts[0])))
        return torch.cat(parts, dim=0)
    try:
        out = fn(x)
        if to_cpu:
            return tuple(t.cpu() for t in out) if isinstance(out, tuple) else out.cpu()
        return out
    except torch.OutOfMemoryError:
        if n <= 1:
            raise
        torch.cuda.empty_cache()
        h = n // 2
        state["max_b"] = min(state["max_b"], h)
        print(f"[encoders_v2] cuda OOM at batch={n}, stepping down max_b={state['max_b']}", flush=True)
        a = _run_chunked(fn, x[:h], state, to_cpu=to_cpu)
        b = _run_chunked(fn, x[h:], state, to_cpu=to_cpu)
        if isinstance(a, tuple):
            return tuple(torch.cat([a[k], b[k]], dim=0) for k in range(len(a)))
        return torch.cat([a, b], dim=0)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1, a.shape[-1])
    bf = b.float().reshape(-1, b.shape[-1])
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=-1).mean().item())


def verify_amp_v2(
    sep: StemSeparator,
    omar: OmarTemporalEncoder,
    mulan: MulanEncoder | None,
    wav: torch.Tensor,
    want_amp: str = "bf16",
) -> dict:
    """Verify autocast modes vs fp32 on a tiny smoke batch before launching bulk run."""
    info = {}
    if not omar.device.startswith("cuda") or want_amp == "fp32":
        sep.amp = "fp32"
        omar.amp = "fp32"
        if mulan is not None:
            mulan.amp = "fp32"
        return {"demucs_amp": "fp32", "omar_amp": "fp32", "mulan_amp": "fp32"}

    has_bf16 = torch.cuda.is_bf16_supported()
    # Demucs STFT/iSTFT is much safer in bf16 or fp32 than fp16
    demucs_cands = (["bf16", "fp32"] if has_bf16 else ["fp32"])
    omar_cands = [want_amp] + (["bf16"] if want_amp == "fp16" and has_bf16 else []) + ["fp32"]
    mulan_cands = (["bf16", "fp16", "fp32"] if has_bf16 else ["fp16", "fp32"])

    w_g = wav.to(omar.device)
    tests = [
        ("demucs", sep, lambda w: sep.separate(w), demucs_cands),
        ("omar", omar, lambda w: omar.extract_pooled(w), omar_cands),
    ]
    if mulan is not None:
        tests.append(("mulan", mulan, lambda w: mulan.audio(w), mulan_cands))

    for name, enc, fn, cands in tests:
        enc.amp = "fp32"
        ref = fn(w_g).cpu()
        chosen, cos = "fp32", 1.0
        for mode in cands:
            if mode == "fp32":
                chosen, cos = "fp32", 1.0
                break
            enc.amp = mode
            try:
                out = fn(w_g).cpu()
                if torch.isfinite(out).all():
                    c = _cosine_sim(out, ref)
                    if c >= 0.992:
                        chosen, cos = mode, c
                        break
                    print(f"[encoders_v2] {name} {mode} cos={c:.5f} < 0.992, fallback", flush=True)
                else:
                    print(f"[encoders_v2] {name} {mode} non-finite, fallback", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[encoders_v2] {name} {mode} err ({e}), fallback", flush=True)
        enc.amp = chosen
        info[f"{name}_amp"] = chosen
        info[f"{name}_cos"] = round(cos, 6)
    torch.cuda.empty_cache()
    return info


def extract_v2_manifest(
    manifest: list[dict],
    chunks_root: str,
    ckpt_dir: str,
    *,
    sep: StemSeparator,
    omar: OmarTemporalEncoder,
    mulan: MulanEncoder | None,
    part: str,
    temporal_k: int = 6,
    batch_chunks: int = 48,
    omar_batch: int = 128,
    ckpt_every: int = 500,
    run_mulan: bool = True,
    rms_norm_omar: bool = True,
    log_every: int = 5,
) -> dict:
    """Process items in batches: HTDemucs 4-stem -> dynamics + stem_active -> OMAR mix temporal
    + OMAR active stems -> optional MuQ-MuLan. Saves atomic slice checkpoints every `ckpt_every` items."""
    t0 = time.time()
    items = [m for m in manifest if len(m["chunks"]) == 3]
    if not items:
        return {"items": 0, "seconds": 0.0, "part": part}

    per_batch = max(1, batch_chunks // 3)
    workers = min(16, max(4, (os.cpu_count() or 4)))
    sep_state = {"max_b": per_batch * 3}
    om_state = {"max_b": omar_batch}
    mu_state = {"max_b": min(omar_batch, 96)}

    n_g = len(omar.groups)
    meta = json.dumps({
        "part": part,
        "temporal_k": temporal_k,
        "stem_names": list(STEM_NAMES),
        "dynamics_dim": DYNAMICS_DIM,
        "demucs_amp": sep.amp,
        "omar_amp": omar.amp,
        "rms_norm_omar": bool(rms_norm_omar),
        "mulan_amp": mulan.amp if (mulan is not None and run_mulan) else "skipped",
        "time": time.time(),
    })

    s_keys: list[str] = []
    s_om, s_omt, s_st, s_act, s_dyn, s_mu = [], [], [], [], [], []
    slice_idx = 0
    done_total = 0
    active_stem_sum = 0
    total_stem_slots = 0

    def load_item(m):
        return np.stack([load_chunk(os.path.join(chunks_root, c)) for c in m["chunks"]])

    def flush_ckpt():
        nonlocal slice_idx, s_keys, s_om, s_omt, s_st, s_act, s_dyn, s_mu
        if not s_keys:
            return
        payload = {
            "keys": np.array(s_keys),
            "omar": np.concatenate(s_om),
            "omar_temporal": np.concatenate(s_omt),
            "omar_stems": np.concatenate(s_st),
            "stem_active": np.concatenate(s_act),
            "dynamics": np.concatenate(s_dyn),
            "meta": meta,
        }
        if run_mulan and s_mu:
            payload["mulan"] = np.concatenate(s_mu)
        for k_arr in ("omar", "omar_temporal", "omar_stems", "dynamics", "mulan"):
            if k_arr in payload and not np.isfinite(payload[k_arr]).all():
                raise RuntimeError(f"non-finite {k_arr} in {part} slice {slice_idx}")
        cp = Path(ckpt_dir) / f"ckpt_v2_{part}_{slice_idx:04d}.npz"
        _save_npz_atomic(cp, **payload)
        print(f"[encoders_v2] saved {cp.name} ({len(s_keys)} items)", flush=True)
        slice_idx += 1
        s_keys, s_om, s_omt, s_st, s_act, s_dyn, s_mu = [], [], [], [], [], [], []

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
            B_items = len(b)
            wav = np.concatenate([futs[i].result() for i in range(start, end)], axis=0)  # (B_items*3, T)
            for i in range(start, end):
                futs[i] = None
            target_sub = min(len(items), end + prefetch)
            while next_sub < target_sub:
                futs.append(pool.submit(load_item, items[next_sub]))
                next_sub += 1

            x = torch.from_numpy(wav)
            if omar.device.startswith("cuda"):
                x = x.pin_memory().to(omar.device, non_blocking=True)

            # 1. HTDemucs 4-stem separation (stays on GPU)
            stems = _run_chunked(sep.separate, x, sep_state, to_cpu=False)  # (N_ch, 4, T)
            # 2. Free 16-dim dynamics + stem_active mask on RAW un-normalized waveforms first!
            dyn, act = compute_chunk_dynamics(x, stems)                      # (N_ch, 16), (N_ch, 4) bool

            # 3. Full-mix OMAR-RQ with K=6 temporal sub-tokens (single-pass RMS norm)
            x_omar = rms_normalize_chunks(x, target_db=omar.target_rms_db) if rms_norm_omar else x
            om_pool, om_temp = _run_chunked(
                lambda w: omar.extract_mix(w, temporal_k=temporal_k, already_normalized=True),
                x_omar,
                om_state,
                to_cpu=True,
            )
            del x_omar

            # 4. Per-stem OMAR-RQ ONLY on active stems (skip silent stems; single-pass RMS norm)
            n_ch = x.shape[0]
            act_flat = act.reshape(-1)
            active_idx = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
            stems_emb_flat = torch.zeros((n_ch * 4, n_g, 1024), dtype=torch.float32)
            if active_idx.numel() > 0:
                stems_flat = stems.reshape(n_ch * 4, -1)[active_idx]
                if rms_norm_omar:
                    stems_flat = rms_normalize_chunks(stems_flat, target_db=omar.target_rms_db)
                act_embs = _run_chunked(
                    lambda w: omar.extract_pooled(w, already_normalized=True),
                    stems_flat,
                    om_state,
                    to_cpu=True,
                )
                stems_emb_flat[active_idx.cpu()] = act_embs
                del stems_flat, act_embs
            active_stem_sum += int(active_idx.numel())
            total_stem_slots += int(n_ch * 4)
            del stems

            # 5. Optional MuQ-MuLan on full mix (for new/upgraded items)
            mu_out = None
            if run_mulan and mulan is not None:
                mu_out = _run_chunked(mulan.audio, x, mu_state, to_cpu=True)
            del x

            s_keys.extend(it["key"] for it in b)
            s_om.append(om_pool.view(B_items, 3, n_g, 1024).numpy().astype(np.float16))
            s_omt.append(om_temp.view(B_items, 3, temporal_k, n_g, 1024).numpy().astype(np.float16))
            s_st.append(stems_emb_flat.view(B_items, 3, 4, n_g, 1024).numpy().astype(np.float16))
            s_act.append(act.cpu().view(B_items, 3, 4).numpy().astype(bool))
            s_dyn.append(dyn.cpu().view(B_items, 3, DYNAMICS_DIM).numpy().astype(np.float16))
            if mu_out is not None:
                s_mu.append(mu_out.view(B_items, 3, -1).numpy().astype(np.float16))

            done_total += B_items
            if len(s_keys) >= ckpt_every:
                flush_ckpt()
            if bi % log_every == 0 or end == len(items):
                rate = done_total / max(time.time() - t_loop, 1e-6)
                act_pct = 100.0 * active_stem_sum / max(total_stem_slots, 1)
                print(
                    f"[encoders_v2] {part} {done_total}/{len(items)} items ({rate:.2f} items/s, "
                    f"active_stems={act_pct:.1f}%, sep_b={sep_state['max_b']} om_b={om_state['max_b']})",
                    flush=True,
                )
            bi += 1
        flush_ckpt()
    finally:
        pool.shutdown(wait=True)

    return {
        "part": part,
        "items": done_total,
        "seconds": round(time.time() - t0, 1),
        "active_stem_pct": round(100.0 * active_stem_sum / max(total_stem_slots, 1), 1),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omar", default=OMAR_DEFAULT)
    ap.add_argument("--mulan", default=MULAN_DEFAULT)
    ap.add_argument("--groups", default=json.dumps(GROUPS_DEFAULT))
    ap.add_argument("--temporal-k", type=int, default=6)
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--omar-batch", type=int, default=128)
    ap.add_argument("--amp", default="bf16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--smoke", help="optional smoke manifest json")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--no-rms-norm-omar", action="store_true", help="disable -16 dB RMS normalization before OMAR-RQ")
    a = ap.parse_args()

    groups = json.loads(a.groups)
    rms_norm_omar = not a.no_rms_norm_omar
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    man = json.loads(Path(a.manifest).read_text())
    need_mulan_any = any(bool(items) and part != "v2_only" for part, items in man.items())

    t_init = time.time()
    sep = StemSeparator("htdemucs", device=dev, amp=a.amp)
    om = OmarTemporalEncoder(
        a.omar, groups=groups, device=dev, amp="fp16" if a.amp != "fp32" else "fp32", rms_norm_omar=rms_norm_omar
    )
    mu = MulanEncoder(a.mulan, device=dev, amp="bf16" if a.amp != "fp32" else "fp32") if need_mulan_any else None
    print(f"[encoders_v2] models loaded on {dev} in {time.time() - t_init:.1f}s (mulan={mu is not None})", flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.smoke:
        sm = json.loads(Path(a.smoke).read_text())
        sm_items = next(iter(sm.values()))
        wav = np.concatenate(
            [np.stack([load_chunk(os.path.join(a.chunks, c)) for c in it["chunks"]]) for it in sm_items],
            axis=0,
        )
        amp_info = verify_amp_v2(sep, om, mu, torch.from_numpy(wav), want_amp=a.amp)
        sm_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "smoke_out")
        os.makedirs(sm_dir, exist_ok=True)
        extract_v2_manifest(
            sm_items, a.chunks, sm_dir, sep=sep, omar=om, mulan=mu, part="smoke",
            temporal_k=a.temporal_k, batch_chunks=6, omar_batch=24, ckpt_every=10,
            run_mulan=(mu is not None), rms_norm_omar=rms_norm_omar,
        )
        sm_files = sorted(Path(sm_dir).glob("ckpt_v2_smoke_*.npz"))
        d = np.load(sm_files[0])
        print(
            f"SMOKE omar={d['omar'].shape} temporal={d['omar_temporal'].shape} "
            f"stems={d['omar_stems'].shape} active={d['stem_active'].mean():.2f} "
            f"dyn={d['dynamics'].shape} amp={json.dumps(amp_info)}",
            flush=True,
        )
        if a.smoke_only:
            print("[encoders_v2] SMOKE ONLY DONE", flush=True)
            raise SystemExit(0)

    for part, items in man.items():
        if not items:
            continue
        run_mu = (part != "v2_only") and (mu is not None)
        res = extract_v2_manifest(
            items, a.chunks, a.out, sep=sep, omar=om, mulan=mu, part=part,
            temporal_k=a.temporal_k, batch_chunks=a.batch_chunks, omar_batch=a.omar_batch,
            ckpt_every=a.ckpt_every, run_mulan=run_mu, rms_norm_omar=rms_norm_omar,
        )
        print("[encoders_v2] done", part, json.dumps(res), flush=True)
    print("[encoders_v2] ALL DONE", flush=True)
