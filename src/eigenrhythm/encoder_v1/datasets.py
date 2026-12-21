"""Zero-Gate Open CC Dataset Manifests & Streaming Loaders for EigenRhythmEncoderV1.

Supports:
  1. `FMA-large` (106k Creative Commons tracks; `fma_metadata/tracks.csv` or `000/000002.mp3` tree)
  2. `MTG-Jamendo` (55k full Creative Commons tracks; `autotagging.tsv` or audio folder tree)
  3. `eigenrhythm`'s existing `data/embeddings_v2/` memmap store + `data/embeddings/` MuQ-MuLan
  4. `ShardedTarDistillDataset` (sequential tar-shard streamer for Colab A100/H100 throughput)
  5. `Stage2CFPairAudioDataset` (graded ListenBrainz / MusicBrainz CF pairs + spectral SVD targets)

100% standalone & genre-agnostic: zero hardcoded genres, artists, or personal library paths.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler

from eigenrhythm.encoder_v1.augs import DomainInvarianceAugmentor, random_crop_or_shift
from eigenrhythm.encoder_v1.frontend import CHUNK_SAMPLES, SAMPLE_RATE

AUDIO_EXTS = {".flac", ".wav", ".ogg", ".opus", ".mp3", ".m4a"}


@dataclass
class AudioTrackRecord:
    track_id: str
    audio_path: str
    source: str                     # e.g. "fma_large", "mtg_jamendo", "embeddings_v2"
    artist_id: str = ""
    duration_s: float = 0.0
    license: str = "CC"
    recording_mbid: str = ""
    teacher_path: str = ""          # optional precomputed teacher .npz path

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> AudioTrackRecord:
        return cls(**json.loads(line))


def save_manifest_jsonl(records: Iterable[AudioTrackRecord], path: str | Path) -> int:
    """Write standardized `AudioTrackRecord` manifest to JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.to_json() + "\n")
            n += 1
    return n


def load_manifest_jsonl(path: str | Path) -> list[AudioTrackRecord]:
    p = Path(path)
    out: list[AudioTrackRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(AudioTrackRecord.from_json(s))
    return out


def _linear_resample_2d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast pure-NumPy/PyTorch resampling fallback `(2, T)` when torchaudio is unavailable."""
    if orig_sr == target_sr or wav.shape[-1] == 0:
        return wav
    try:
        import torchaudio.functional as AF

        return AF.resample(torch.from_numpy(wav), orig_sr, target_sr).numpy()
    except Exception:  # noqa: BLE001
        t_in = wav.shape[-1]
        t_out = max(1, round(t_in * (target_sr / float(orig_sr))))
        t = torch.from_numpy(wav).unsqueeze(0)  # (1, 2, T)
        out = torch.nn.functional.interpolate(t, size=t_out, mode="linear", align_corners=False)
        return out.squeeze(0).numpy()


def load_stereo_audio(
    path_or_buf: str | Path | io.BytesIO,
    *,
    target_sr: int = SAMPLE_RATE,
    chunk_samples: int = CHUNK_SAMPLES,
    random_crop: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Decode audio file/buffer to stereo `(2, chunk_samples)` float32 tensor at `target_sr`.

    Mono files are cleanly broadcast to `(2, T)` so Mid=x and Side=0.
    """
    y, sr = sf.read(path_or_buf, dtype="float32", always_2d=True)  # (T, C)
    if y.shape[1] == 1:
        y2 = np.repeat(y, 2, axis=1)
    else:
        y2 = y[:, :2]
    wav = np.ascontiguousarray(y2.T, dtype=np.float32)  # (2, T)
    if int(sr) != int(target_sr):
        wav = _linear_resample_2d(wav, int(sr), int(target_sr))
    t_wav = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    if random_crop:
        return random_crop_or_shift(t_wav, target_samples=chunk_samples, generator=generator)
    # Deterministic center crop / zero-pad for validation & inference
    t = t_wav.shape[-1]
    if t >= chunk_samples:
        start = (t - chunk_samples) // 2
        return t_wav[:, start : start + chunk_samples].contiguous()
    return torch.nn.functional.pad(t_wav, (0, chunk_samples - t))


def build_fma_manifest(
    fma_audio_dir: str | Path,
    *,
    tracks_csv: str | Path | None = None,
    subset: str = "large",
    teacher_dir: str | Path | None = None,
) -> list[AudioTrackRecord]:
    """Build a zero-gate manifest for FMA-large (106k CC tracks) from `tracks.csv` or audio dir.

    Supports both official 3-header `fma_metadata/tracks.csv` (parsing `track_id`, `artist.id`,
    `track.duration`, `track.license`, `set.subset`) and direct directory scan (`000/000002.mp3`).
    """
    audio_root = Path(fma_audio_dir)
    t_root = Path(teacher_dir) if teacher_dir is not None else None
    records: list[AudioTrackRecord] = []

    if tracks_csv is not None and Path(tracks_csv).exists():
        with Path(tracks_csv).open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            hdr0 = next(reader, None)
            hdr1 = next(reader, None)
            hdr2 = next(reader, None)
            if not (hdr0 and hdr1):
                return records
            # Official FMA tracks.csv uses 3 header rows; single-header simplified CSV also supported
            if hdr2 and (hdr2[0].strip().lower() == "track_id" or hdr0[0].strip() == ""):
                col_names = [f"{a.strip()}.{b.strip()}".strip(".") for a, b in zip(hdr0, hdr1)]
                rows_iter = reader
            else:
                col_names = [c.strip() for c in hdr0]
                rows_iter = [r for r in (hdr1, hdr2) if r] + list(reader)

            col_idx = {name: i for i, name in enumerate(col_names)}
            idx_art = col_idx.get("artist.id", col_idx.get("artist_id", -1))
            idx_dur = col_idx.get("track.duration", col_idx.get("duration", -1))
            idx_lic = col_idx.get("track.license", col_idx.get("license", -1))
            idx_sub = col_idx.get("set.subset", col_idx.get("subset", -1))

            for row in rows_iter:
                if not row or not row[0].strip().isdigit():
                    continue
                tid_int = int(row[0].strip())
                if subset and subset != "all" and idx_sub >= 0 and idx_sub < len(row):
                    row_sub = row[idx_sub].strip().lower()
                    if subset == "small" and row_sub != "small":
                        continue
                    if subset == "medium" and row_sub not in ("small", "medium"):
                        continue
                tid_str = f"{tid_int:06d}"
                sub_dir = tid_str[:3]
                cand = None
                for ext in (".mp3", ".ogg", ".opus", ".flac", ".wav"):
                    p = audio_root / sub_dir / f"{tid_str}{ext}"
                    if p.exists():
                        cand = p
                        break
                if cand is None:
                    continue
                dur = 0.0
                if idx_dur >= 0 and idx_dur < len(row):
                    try:
                        dur = float(row[idx_dur])
                    except ValueError:
                        dur = 0.0
                art = f"fma_artist:{row[idx_art].strip()}" if (0 <= idx_art < len(row) and row[idx_art].strip()) else ""
                lic = row[idx_lic].strip() if (0 <= idx_lic < len(row) and row[idx_lic].strip()) else "CC"
                tp = ""
                if t_root is not None:
                    cand_t = t_root / sub_dir / f"{tid_str}.npz"
                    if cand_t.exists():
                        tp = str(cand_t)
                records.append(
                    AudioTrackRecord(
                        track_id=f"fma:{tid_str}",
                        audio_path=str(cand),
                        source=f"fma_{subset}",
                        artist_id=art,
                        duration_s=dur,
                        license=lic,
                        teacher_path=tp,
                    )
                )
        return records

    # Directory-scan fallback (zero metadata required)
    if audio_root.exists():
        for p in sorted(audio_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
                continue
            tid = p.stem
            tp = ""
            if t_root is not None:
                cand_t = t_root / p.relative_to(audio_root).with_suffix(".npz")
                if cand_t.exists():
                    tp = str(cand_t)
            records.append(
                AudioTrackRecord(
                    track_id=f"fma:{tid}",
                    audio_path=str(p),
                    source=f"fma_{subset}",
                    teacher_path=tp,
                )
            )
    return records


def build_mtg_jamendo_manifest(
    jamendo_audio_dir: str | Path,
    *,
    tsv_path: str | Path | None = None,
    teacher_dir: str | Path | None = None,
) -> list[AudioTrackRecord]:
    """Build a zero-gate manifest for MTG-Jamendo (55k full CC tracks).

    Parses official `autotagging.tsv` (`TRACK_ID ARTIST_ID ALBUM_ID PATH DURATION TAGS...`, ignoring
    genre/tag strings to stay 100% genre-agnostic!) or falls back to recursive audio scan.
    """
    audio_root = Path(jamendo_audio_dir)
    t_root = Path(teacher_dir) if teacher_dir is not None else None
    records: list[AudioTrackRecord] = []

    if tsv_path is not None and Path(tsv_path).exists():
        with Path(tsv_path).open("r", encoding="utf-8", errors="replace") as f:
            header = f.readline()
            if not header:
                return records
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                tid, art_id, _alb_id, rel_path, dur_s = parts[0], parts[1], parts[2], parts[3], parts[4]
                cand = audio_root / rel_path
                if not cand.exists():
                    # Try stem with alternate audio extension (e.g. opus/flac re-encode)
                    for ext in (".mp3", ".opus", ".ogg", ".flac", ".wav"):
                        alt = (audio_root / rel_path).with_suffix(ext)
                        if alt.exists():
                            cand = alt
                            break
                if not cand.exists():
                    continue
                try:
                    dur = float(dur_s)
                except ValueError:
                    dur = 0.0
                tp = ""
                if t_root is not None:
                    cand_t = (t_root / rel_path).with_suffix(".npz")
                    if cand_t.exists():
                        tp = str(cand_t)
                records.append(
                    AudioTrackRecord(
                        track_id=f"jamendo:{tid}",
                        audio_path=str(cand),
                        source="mtg_jamendo",
                        artist_id=f"jamendo_artist:{art_id}" if art_id else "",
                        duration_s=dur,
                        license="CC",
                        teacher_path=tp,
                    )
                )
        return records

    if audio_root.exists():
        for p in sorted(audio_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
                continue
            tp = ""
            if t_root is not None:
                cand_t = t_root / p.relative_to(audio_root).with_suffix(".npz")
                if cand_t.exists():
                    tp = str(cand_t)
            records.append(
                AudioTrackRecord(
                    track_id=f"jamendo:{p.stem}",
                    audio_path=str(p),
                    source="mtg_jamendo",
                    teacher_path=tp,
                )
            )
    return records


def _load_teacher_npz(path: str | Path) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as d:
        out: dict[str, torch.Tensor] = {}
        for k in (
            "omar_mix",
            "omar_mix_whitened",
            "omar_stems",
            "stem_active",
            "mulan",
            "mulan_whitened",
            "clap2",
            "clap2_whitened",
            "mert",
            "dynamics",
            "trajectory",
        ):
            if k in d.files:
                out[k] = torch.from_numpy(np.array(d[k], dtype=np.float32))
        return out


class OpenCCAudioDataset(Dataset):
    """Streaming PyTorch Dataset for FMA-large, MTG-Jamendo, or merged JSONL CC manifests."""

    def __init__(
        self,
        records: list[AudioTrackRecord],
        *,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        augmentor: DomainInvarianceAugmentor | None = None,
        random_crop: bool = True,
        require_teachers: bool = False,
    ):
        self.records = [r for r in records if (not require_teachers or bool(r.teacher_path))]
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.augmentor = augmentor
        self.random_crop = bool(random_crop)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        wav = load_stereo_audio(
            rec.audio_path,
            target_sr=self.sample_rate,
            chunk_samples=self.chunk_samples,
            random_crop=self.random_crop,
        )
        if self.augmentor is not None:
            wav = self.augmentor(wav)
        item: dict = {
            "track_id": rec.track_id,
            "artist_id": rec.artist_id,
            "source": rec.source,
            "audio": wav,
        }
        if rec.teacher_path:
            item["teachers"] = _load_teacher_npz(rec.teacher_path)
        return item


class FMALargeDataset(OpenCCAudioDataset):
    """Zero-gate FMA-large (106k tracks) dataset loader."""

    @classmethod
    def from_dir(
        cls,
        fma_audio_dir: str | Path,
        *,
        tracks_csv: str | Path | None = None,
        subset: str = "large",
        teacher_dir: str | Path | None = None,
        augmentor: DomainInvarianceAugmentor | None = None,
        random_crop: bool = True,
    ) -> FMALargeDataset:
        recs = build_fma_manifest(
            fma_audio_dir, tracks_csv=tracks_csv, subset=subset, teacher_dir=teacher_dir
        )
        return cls(recs, augmentor=augmentor, random_crop=random_crop)


class MTGJamendoDataset(OpenCCAudioDataset):
    """Zero-gate MTG-Jamendo (55k full tracks) dataset loader."""

    @classmethod
    def from_dir(
        cls,
        jamendo_audio_dir: str | Path,
        *,
        tsv_path: str | Path | None = None,
        teacher_dir: str | Path | None = None,
        augmentor: DomainInvarianceAugmentor | None = None,
        random_crop: bool = True,
    ) -> MTGJamendoDataset:
        recs = build_mtg_jamendo_manifest(
            jamendo_audio_dir, tsv_path=tsv_path, teacher_dir=teacher_dir
        )
        return cls(recs, augmentor=augmentor, random_crop=random_crop)


class EmbeddingsV2TeacherDataset(Dataset):
    """Paired audio + Stage 1 teacher dataset reading `eigenrhythm`'s `data/embeddings_v2/` memmap store.

    Pairs each `(key, section_idx)` chunk audio file with its precomputed `HTDemucs` 4-stem `OMAR-RQ`
    + `K=6` temporal `OMAR-RQ` + `stem_active` + 16-d `dynamics` + `MuQ-MuLan` teacher targets!
    Zero GPU teacher recomputation needed for items already in `data/embeddings_v2/`.
    """

    def __init__(
        self,
        v2_dir: str | Path,
        emb_dir: str | Path,
        chunk_paths_by_key: dict[str, list[str | Path]],
        *,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        augmentor: DomainInvarianceAugmentor | None = None,
    ):
        self.v2_dir = Path(v2_dir)
        self.emb_dir = Path(emb_dir)
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.augmentor = augmentor

        v2_keys: list[str] = json.loads((self.v2_dir / "keys.json").read_text())
        self.v2_index = {k: i for i, k in enumerate(v2_keys)}
        self.omar_temporal = np.load(self.v2_dir / "omar_temporal.npy", mmap_mode="r")  # (N, S, K, G, 1024)
        self.omar_stems = np.load(self.v2_dir / "omar_stems.npy", mmap_mode="r")        # (N, S, 4, G, 1024)
        self.stem_active = np.load(self.v2_dir / "stem_active.npy", mmap_mode="r")      # (N, S, 4)
        self.dynamics = np.load(self.v2_dir / "dynamics.npy", mmap_mode="r")            # (N, S, 16)
        # Optional v1.2 verified teachers (require pre-whitened 512-d CLAP2-L, never raw 960-d!)
        clap2_p = self.v2_dir / "clap2_l_whitened.npy"
        if clap2_p.exists():
            c2_arr = np.load(clap2_p, mmap_mode="r")
            if c2_arr.shape[-1] != 512:
                raise ValueError(f"Expected 512-d whitened CLAP2-L targets in {clap2_p}, got shape {c2_arr.shape}")
            self.clap2 = c2_arr
        else:
            self.clap2 = None
        mert_p = self.v2_dir / "mert_330m.npy"
        self.mert = np.load(mert_p, mmap_mode="r") if mert_p.exists() else None

        # Load legacy MuQ-MuLan vectors aligned by key
        self.mulan_by_key: dict[str, np.ndarray] = {}
        if self.emb_dir.exists():
            for p in sorted(self.emb_dir.glob("*.npz")):
                if p.name == "texts.npz" or p.name.startswith("smoke"):
                    continue
                with np.load(p, allow_pickle=False) as d:
                    if "keys" in d.files and "mulan" in d.files:
                        ks = d["keys"].tolist()
                        mu = np.array(d["mulan"])
                        for i, k in enumerate(ks):
                            self.mulan_by_key[k] = mu[i]

        # Build flat list of `(key, v2_row, section_idx, chunk_path)` entries
        self.samples: list[tuple[str, int, int, str]] = []
        n_sec = int(self.omar_temporal.shape[1])
        for k, paths in chunk_paths_by_key.items():
            row = self.v2_index.get(k)
            if row is None or k not in self.mulan_by_key:
                continue
            for sec_i in range(min(n_sec, len(paths))):
                p = Path(paths[sec_i])
                if p.exists():
                    self.samples.append((k, row, sec_i, str(p)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        key, row, sec_i, path = self.samples[idx]
        wav = load_stereo_audio(
            path,
            target_sr=self.sample_rate,
            chunk_samples=self.chunk_samples,
            random_crop=False,
        )
        if self.augmentor is not None:
            wav = self.augmentor(wav)
        teachers = {
            "omar_mix": torch.from_numpy(np.array(self.omar_temporal[row, sec_i], dtype=np.float32)),
            "omar_stems": torch.from_numpy(np.array(self.omar_stems[row, sec_i], dtype=np.float32)),
            "stem_active": torch.from_numpy(np.array(self.stem_active[row, sec_i], dtype=np.float32)),
            "dynamics": torch.from_numpy(np.array(self.dynamics[row, sec_i], dtype=np.float32)),
            "mulan": torch.from_numpy(np.array(self.mulan_by_key[key][sec_i], dtype=np.float32)),
        }
        if self.clap2 is not None:
            c2 = self.clap2[row, sec_i] if self.clap2.ndim == 3 else self.clap2[row]
            teachers["clap2"] = torch.from_numpy(np.array(c2, dtype=np.float32))
        if self.mert is not None:
            mt = self.mert[row, sec_i] if self.mert.ndim == 4 else self.mert[row]
            teachers["mert"] = torch.from_numpy(np.array(mt, dtype=np.float32))
        return {
            "track_id": f"{key}:s{sec_i}",
            "audio": wav,
            "teachers": teachers,
        }


class ShardedTarDistillDataset(IterableDataset):
    """Sequential `.tar` shard streamer for high-throughput Colab GPU/TPU training.

    Each tar shard contains paired `<stem>.<audio_ext>` and optional `<stem>.npz` teacher files.
    Supports multi-worker sharding (`get_worker_info()`), per-epoch shard shuffling, and a local
    shuffle buffer so workers never duplicate samples across batches.
    """

    def __init__(
        self,
        shard_paths: list[str | Path],
        *,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        augmentor: DomainInvarianceAugmentor | None = None,
        random_crop: bool = False,
        shuffle_shards: bool = True,
        shuffle_buffer: int = 256,
        seed: int = 7,
    ):
        super().__init__()
        self.shard_paths = [Path(p) for p in shard_paths]
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.augmentor = augmentor
        self.random_crop = bool(random_crop)
        self.shuffle_shards = bool(shuffle_shards)
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _raw_iter(self, shards: list[Path], rng: np.random.Generator) -> Iterator[dict]:
        for sp in shards:
            if not sp.exists():
                continue
            pending_audio: dict[str, bytes] = {}
            pending_teacher: dict[str, bytes] = {}
            with tarfile.open(sp, "r:*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    p = Path(member.name)
                    stem = str(p.with_suffix(""))
                    ext = p.suffix.lower()
                    data = fobj.read()
                    if ext in AUDIO_EXTS:
                        pending_audio[stem] = data
                    elif ext == ".npz":
                        pending_teacher[stem] = data

            stems = list(pending_audio.keys())
            if self.shuffle_shards and len(stems) > 1:
                rng.shuffle(stems)
            for stem in stems:
                aud_bytes = pending_audio[stem]
                wav = load_stereo_audio(
                    io.BytesIO(aud_bytes),
                    target_sr=self.sample_rate,
                    chunk_samples=self.chunk_samples,
                    random_crop=self.random_crop,
                )
                if self.augmentor is not None:
                    wav = self.augmentor(wav)
                item: dict = {"track_id": stem, "audio": wav}
                if stem in pending_teacher:
                    item["teachers"] = _load_teacher_npz(io.BytesIO(pending_teacher[stem]))
                yield item

    def __iter__(self) -> Iterator[dict]:
        wi = torch.utils.data.get_worker_info()
        shards = list(self.shard_paths)
        epoch = self._epoch
        self._epoch += 1
        # Audit #6 P0-6: shuffle shards with a worker-INDEPENDENT seed BEFORE striding across workers
        # so every shard is visited by exactly one worker (0% drop, 0% duplicate).
        if self.shuffle_shards and len(shards) > 1:
            shard_rng = np.random.default_rng(self.seed + epoch * 1009)
            order = shard_rng.permutation(len(shards))
            shards = [shards[int(i)] for i in order]
        if wi is not None and wi.num_workers > 1:
            shards = shards[wi.id :: wi.num_workers]
        rng = np.random.default_rng(self.seed + epoch * 1009 + (wi.id if wi is not None else 0))

        if self.shuffle_buffer <= 1:
            yield from self._raw_iter(shards, rng)
            return

        buf: list[dict] = []
        for item in self._raw_iter(shards, rng):
            buf.append(item)
            if len(buf) >= self.shuffle_buffer:
                pick = int(rng.integers(0, len(buf)))
                buf[pick], buf[-1] = buf[-1], buf[pick]
                yield buf.pop()
        while buf:
            pick = int(rng.integers(0, len(buf)))
            buf[pick], buf[-1] = buf[-1], buf[pick]
            yield buf.pop()


@dataclass
class CFPairRecord:
    key_a: str
    key_b: str
    weight: float
    artist_a: int
    artist_b: int


class Stage2CFPairAudioDataset(Dataset):
    """Graded ListenBrainz / MusicBrainz CF pair dataset streaming stereo audio pairs for Stage 2."""

    def __init__(
        self,
        pairs: list[CFPairRecord],
        audio_path_by_key: dict[str, str | Path],
        *,
        svd_by_key: dict[str, np.ndarray] | None = None,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        augmentor: DomainInvarianceAugmentor | None = None,
    ):
        self.pairs = [
            p for p in pairs if p.key_a in audio_path_by_key and p.key_b in audio_path_by_key
        ]
        self.audio_path_by_key = {k: str(v) for k, v in audio_path_by_key.items()}
        self.key_to_idx = {k: i for i, k in enumerate(sorted(self.audio_path_by_key.keys()))}
        self.svd_by_key = svd_by_key or {}
        self.svd_dim = 0
        if self.svd_by_key:
            first_v = next(iter(self.svd_by_key.values()))
            self.svd_dim = int(np.asarray(first_v).shape[-1])
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        pr = self.pairs[idx]
        wa = load_stereo_audio(
            self.audio_path_by_key[pr.key_a],
            target_sr=self.sample_rate,
            chunk_samples=self.chunk_samples,
            random_crop=True,
        )
        wb = load_stereo_audio(
            self.audio_path_by_key[pr.key_b],
            target_sr=self.sample_rate,
            chunk_samples=self.chunk_samples,
            random_crop=True,
        )
        if self.augmentor is not None:
            wa = self.augmentor(wa)
            wb = self.augmentor(wb)
        out = {
            "audio_a": wa,
            "audio_b": wb,
            "weight": torch.tensor(float(pr.weight), dtype=torch.float32),
            "artist_a": torch.tensor(int(pr.artist_a), dtype=torch.long),
            "artist_b": torch.tensor(int(pr.artist_b), dtype=torch.long),
            "idx_a": torch.tensor(int(self.key_to_idx[pr.key_a]), dtype=torch.long),
            "idx_b": torch.tensor(int(self.key_to_idx[pr.key_b]), dtype=torch.long),
        }
        # P7-16 fix: ALWAYS emit fixed-shape svd_a/svd_b + boolean masks when svd_by_key is provided
        # so DataLoader default_collate never crashes with KeyError('svd_a') on partially covered batches!
        if self.svd_dim > 0:
            has_a = pr.key_a in self.svd_by_key
            has_b = pr.key_b in self.svd_by_key
            out["svd_a"] = (
                torch.from_numpy(np.asarray(self.svd_by_key[pr.key_a], dtype=np.float32))
                if has_a
                else torch.zeros(self.svd_dim, dtype=torch.float32)
            )
            out["svd_b"] = (
                torch.from_numpy(np.asarray(self.svd_by_key[pr.key_b], dtype=np.float32))
                if has_b
                else torch.zeros(self.svd_dim, dtype=torch.float32)
            )
            out["has_svd_a"] = torch.tensor(has_a, dtype=torch.bool)
            out["has_svd_b"] = torch.tensor(has_b, dtype=torch.bool)
        return out


def build_stage2_pairs_from_db(
    db_path: str | Path,
    audio_path_by_key: dict[str, str | Path],
    *,
    exclude_artists: set[str] | None = None,
    seed: int = 7,
) -> tuple[list[CFPairRecord], dict[str, int]]:
    """Build Stage 2 CF pairs directly from `library.db` global ListenBrainz + MusicBrainz tables.

    Strictly excludes `exclude_artists` for zero-leakage unseen-artist generalization.
    """
    from eigenrhythm.model.data import EmbeddingStore
    from eigenrhythm.model.taste_projector import build_cf_pairs

    avail_keys = sorted(audio_path_by_key.keys())
    # Minimal duck-typed store carrying only key membership for build_cf_pairs
    dummy_store = EmbeddingStore(
        keys=avail_keys,
        omar=np.zeros((0, 3, 3, 1), dtype=np.float16),
        mulan=np.zeros((0, 3, 1), dtype=np.float16),
    )
    ds = build_cf_pairs(db_path, dummy_store, exclude_artists=exclude_artists, seed=seed)
    art_codes = {a: i for i, a in enumerate(sorted(set(ds.artist_of)))}
    max_w = float(ds.weights.max()) + 1e-6 if len(ds.weights) else 1.0

    recs: list[CFPairRecord] = []
    for (ia, ib), w in zip(ds.pairs, ds.weights):
        ka, kb = ds.keys[int(ia)], ds.keys[int(ib)]
        recs.append(
            CFPairRecord(
                key_a=ka,
                key_b=kb,
                weight=float(np.clip(float(w) / max_w, 0.15, 1.0)),
                artist_a=art_codes[ds.artist_of[int(ia)]],
                artist_b=art_codes[ds.artist_of[int(ib)]],
            )
        )
    return recs, ds.pair_counts


def pack_audio_teacher_shards(
    records: list[AudioTrackRecord],
    out_dir: str | Path,
    *,
    items_per_shard: int = 512,
    prefix: str = "shard",
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Path]:
    """Pack audio + optional teacher `.npz` pairs into sequential `.tar` shards for Colab upload."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    for s_idx, start in enumerate(range(0, len(records), items_per_shard)):
        batch = records[start : start + items_per_shard]
        sp = out / f"{prefix}_{s_idx:04d}.tar"
        tmp = out / f".tmp_{prefix}_{s_idx:04d}.tar"
        with tarfile.open(tmp, "w") as tf:
            for rec in batch:
                ap = Path(rec.audio_path)
                if not ap.exists():
                    continue
                safe_id = rec.track_id.replace(":", "_").replace("/", "_")
                tf.add(ap, arcname=f"{safe_id}{ap.suffix.lower()}")
                if rec.teacher_path and Path(rec.teacher_path).exists():
                    tf.add(rec.teacher_path, arcname=f"{safe_id}.npz")
        tmp.replace(sp)
        shards.append(sp)
        if on_progress is not None:
            on_progress(min(start + len(batch), len(records)), len(records))
    return shards


# ---------------------------------------------------------------------------
# DINO-Style `e-means` Cluster-Balanced Curation & Hard-Negative Loader (v1.1)
# ---------------------------------------------------------------------------


def fit_emeans_clusters(
    embeddings: np.ndarray,
    k: int,
    *,
    n_iter: int = 20,
    batch_size: int = 4096,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit spherical k-means / `faiss.contrib.e_means` clusters for DINO-style dataset curation.

    Uses `faiss.contrib.e_means` (or `faiss.Kmeans`) when `faiss` is installed, falling back to a
    deterministic mini-batch spherical k-means implementation in pure NumPy/PyTorch so zero extra
    dependencies are required.

    Returns:
        cluster_ids: `(N,)` int64 cluster assignments in `[0, k_eff)`
        centroids: `(k_eff, D)` unit-norm float32 centroids
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {arr.shape}")
    N, D = arr.shape
    k_eff = max(1, min(int(k), N))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    X = np.ascontiguousarray(arr / np.maximum(norms, 1e-8), dtype=np.float32)

    if k_eff == 1:
        c0 = X.mean(axis=0, keepdims=True)
        c0 /= np.maximum(np.linalg.norm(c0, axis=1, keepdims=True), 1e-8)
        return np.zeros(N, dtype=np.int64), c0.astype(np.float32)

    # Fast path: FAISS `e_means` (arXiv:2611.09501) or `faiss.Kmeans` if installed
    try:
        import faiss  # type: ignore[import-not-found]

        if hasattr(faiss, "contrib") and hasattr(faiss.contrib, "e_means"):
            centroids, _ = faiss.contrib.e_means.emeans(
                X, k_eff, niter=int(n_iter), spherical=True, seed=int(seed)
            )
            centroids = np.asarray(centroids, dtype=np.float32)
        else:
            km = faiss.Kmeans(D, k_eff, niter=int(n_iter), spherical=True, seed=int(seed), verbose=False)
            km.train(X)
            centroids = np.asarray(km.centroids, dtype=np.float32)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
        idx = faiss.IndexFlatIP(D)
        idx.add(centroids)
        _, assign = idx.search(X, 1)
        return assign[:, 0].astype(np.int64), centroids.astype(np.float32)
    except Exception:  # noqa: BLE001, S110
        pass

    # Pure NumPy/PyTorch mini-batch spherical k-means fallback (k-means++ seeding + empty re-seed)
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(X)

    # Fast k-means++ seeding over a bounded subsample for O(k * D) speed
    sub_n = min(N, max(k_eff * 8, 4096))
    sub_idx = rng.choice(N, size=sub_n, replace=False) if sub_n < N else np.arange(N)
    X_sub = X[sub_idx]
    cents = np.empty((k_eff, D), dtype=np.float32)
    cents[0] = X_sub[int(rng.integers(0, sub_n))]
    min_dist = np.full(sub_n, np.inf, dtype=np.float32)
    for ci in range(1, k_eff):
        d_new = np.maximum(0.0, 1.0 - X_sub @ cents[ci - 1])
        min_dist = np.minimum(min_dist, d_new)
        probs = min_dist.astype(np.float64)
        s = probs.sum()
        if s <= 1e-12:
            pick = int(rng.integers(0, sub_n))
        else:
            pick = int(rng.choice(sub_n, p=probs / s))
        cents[ci] = X_sub[pick]

    C_t = torch.from_numpy(cents)
    bs = min(N, max(int(batch_size), k_eff * 2))
    counts = torch.ones(k_eff, dtype=torch.float32)

    for it in range(max(1, int(n_iter))):
        if bs < N:
            sel = torch.from_numpy(rng.choice(N, size=bs, replace=False))
            xb = X_t[sel]
        else:
            xb = X_t
        sims = xb @ C_t.T  # (bs, k_eff)
        best_c = sims.argmax(dim=1)

        # Accumulate mini-batch updates + empty-cluster donor re-seeding
        sums = torch.zeros_like(C_t)
        sums.index_add_(0, best_c, xb)
        b_cnt = torch.bincount(best_c, minlength=k_eff).float()
        non_empty = b_cnt > 0
        if non_empty.any():
            lr_c = (b_cnt[non_empty] / (counts[non_empty] + b_cnt[non_empty])).unsqueeze(1)
            mean_b = sums[non_empty] / b_cnt[non_empty].unsqueeze(1)
            C_t[non_empty] = (1.0 - lr_c) * C_t[non_empty] + lr_c * mean_b
            counts[non_empty] += b_cnt[non_empty]
        # Re-seed any empty cluster to the worst-covered point in the batch
        empty_ids = torch.where(~non_empty)[0]
        if len(empty_ids) > 0 and it < max(1, int(n_iter)) - 1:
            worst = sims.amax(dim=1).argsort()[: len(empty_ids)]
            C_t[empty_ids] = xb[worst]
            counts[empty_ids] = 1.0
        C_t = torch.nn.functional.normalize(C_t, dim=-1)

    # Final exact assignment over full dataset in chunks
    assign_out = np.empty(N, dtype=np.int64)
    for i0 in range(0, N, 8192):
        i1 = min(N, i0 + 8192)
        assign_out[i0:i1] = (X_t[i0:i1] @ C_t.T).argmax(dim=1).numpy()
    return assign_out, C_t.numpy().astype(np.float32)


def deduplicate_by_cluster(
    embeddings: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    cos_threshold: float = 0.985,
) -> np.ndarray:
    """Greedy within-cluster near-duplicate removal returning boolean keep mask `(N,)`."""
    arr = np.asarray(embeddings, dtype=np.float32)
    N = arr.shape[0]
    X = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    keep = np.ones(N, dtype=bool)
    by_c: dict[int, list[int]] = {}
    for i, c in enumerate(cids.tolist()):
        by_c.setdefault(c, []).append(i)
    for idxs in by_c.values():
        if len(idxs) <= 1:
            continue
        kept_local: list[int] = []
        for idx in idxs:
            if not kept_local:
                kept_local.append(idx)
                continue
            sims = X[kept_local] @ X[idx]
            if float(sims.max()) >= float(cos_threshold):
                keep[idx] = False
            else:
                kept_local.append(idx)
    return keep


def compute_cluster_balanced_weights(
    cluster_ids: np.ndarray,
    *,
    beta: float = 0.15,
    keep_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute DINO-style inverse-power cluster-balanced sampling weights `w_i ~ |c_i|^(beta - 1)`.

    - `beta = 0.0`: strictly uniform probability per non-empty cluster (maximum niche boost)
    - `beta = 0.15` (default): gentle inverse-power balancing preventing both mainstream dominance
      and singleton-noise oversampling
    - `beta = 1.0`: uniform probability per track
    """
    cids = np.asarray(cluster_ids, dtype=np.int64)
    N = len(cids)
    if N == 0:
        return np.zeros(0, dtype=np.float64)
    mask = np.ones(N, dtype=bool) if keep_mask is None else np.asarray(keep_mask, dtype=bool)
    if not mask.any():
        return np.zeros(N, dtype=np.float64)

    active_c = cids[mask]
    uniq, counts = np.unique(active_c, return_counts=True)
    count_map = dict(zip(uniq.tolist(), counts.tolist()))
    weights = np.zeros(N, dtype=np.float64)
    exp = float(beta) - 1.0
    for i in np.where(mask)[0]:
        c_sz = count_map[int(cids[i])]
        weights[i] = float(c_sz) ** exp
    w_sum = weights.sum()
    if w_sum > 0:
        weights /= w_sum
    return weights


class ClusterBalancedCuratedSampler(Sampler[int]):
    """DINO-style `e-means` cluster-balanced PyTorch `Sampler` for FMA + Jamendo + LB curation.

    Ensures mainstream genres never drown out underground niches, with optional cluster-local
    hard-negative batch grouping (`cluster_batch_frac > 0`) for Stage 2 SigLIP training.
    """

    def __init__(
        self,
        cluster_ids: np.ndarray,
        *,
        num_samples: int | None = None,
        beta: float = 0.15,
        keep_mask: np.ndarray | None = None,
        seed: int = 7,
    ):
        self.cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
        self.beta = float(beta)
        self.seed = int(seed)
        self.epoch = 0
        self.weights = compute_cluster_balanced_weights(
            self.cluster_ids, beta=self.beta, keep_mask=keep_mask
        )
        self.valid_indices = np.where(self.weights > 0.0)[0]
        self.num_samples = int(num_samples) if num_samples is not None else len(self.valid_indices)
        self._by_cluster: dict[int, np.ndarray] = {}
        for c in np.unique(self.cluster_ids[self.valid_indices]):
            self._by_cluster[int(c)] = self.valid_indices[self.cluster_ids[self.valid_indices] == c]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def sample_cluster_hard_negative_batch(
        self,
        batch_size: int,
        *,
        clusters_per_batch: int = 4,
        seed: int | None = None,
    ) -> list[int]:
        """Draw a cluster-local hard-negative minibatch (multiple items from `clusters_per_batch` clusters)."""
        rng = np.random.default_rng(self.seed + self.epoch if seed is None else seed)
        c_keys = np.array(sorted(self._by_cluster.keys()), dtype=np.int64)
        c_probs = np.array([len(self._by_cluster[int(c)]) ** self.beta for c in c_keys], dtype=np.float64)
        c_probs /= c_probs.sum() + 1e-12
        k_c = max(1, min(int(clusters_per_batch), len(c_keys)))
        chosen_c = rng.choice(c_keys, size=k_c, replace=False, p=c_probs)
        per_c = max(1, int(batch_size) // k_c)
        batch: list[int] = []
        for ci, c in enumerate(chosen_c):
            members = self._by_cluster[int(c)]
            need = int(batch_size) - len(batch) if ci == k_c - 1 else per_c
            picked = rng.choice(members, size=need, replace=len(members) < need)
            batch.extend(int(x) for x in picked)
        return batch[: int(batch_size)]

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        if len(self.valid_indices) == 0 or self.num_samples <= 0:
            return iter([])
        probs = self.weights[self.valid_indices]
        probs = probs / (probs.sum() + 1e-12)
        drawn = rng.choice(self.valid_indices, size=self.num_samples, replace=True, p=probs)
        return iter(int(i) for i in drawn.tolist())

    def __len__(self) -> int:
        return self.num_samples
