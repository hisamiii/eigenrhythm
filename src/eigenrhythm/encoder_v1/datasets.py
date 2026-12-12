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
from torch.utils.data import Dataset, IterableDataset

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
        for k in ("omar_mix", "omar_stems", "stem_active", "mulan", "dynamics", "trajectory"):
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
        return {
            "track_id": f"{key}:s{sec_i}",
            "audio": wav,
            "teachers": {
                "omar_mix": torch.from_numpy(np.array(self.omar_temporal[row, sec_i], dtype=np.float32)),
                "omar_stems": torch.from_numpy(np.array(self.omar_stems[row, sec_i], dtype=np.float32)),
                "stem_active": torch.from_numpy(np.array(self.stem_active[row, sec_i], dtype=np.float32)),
                "dynamics": torch.from_numpy(np.array(self.dynamics[row, sec_i], dtype=np.float32)),
                "mulan": torch.from_numpy(np.array(self.mulan_by_key[key][sec_i], dtype=np.float32)),
            },
        }


class ShardedTarDistillDataset(IterableDataset):
    """Sequential `.tar` shard streamer for high-throughput Colab A100/H100 training.

    Each tar shard contains paired `<stem>.<audio_ext>` and optional `<stem>.npz` teacher files.
    """

    def __init__(
        self,
        shard_paths: list[str | Path],
        *,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        augmentor: DomainInvarianceAugmentor | None = None,
        random_crop: bool = True,
    ):
        super().__init__()
        self.shard_paths = [Path(p) for p in shard_paths]
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.augmentor = augmentor
        self.random_crop = bool(random_crop)

    def __iter__(self) -> Iterator[dict]:
        for sp in self.shard_paths:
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

            for stem, aud_bytes in pending_audio.items():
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
        self.svd_by_key = svd_by_key or {}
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
        }
        if pr.key_a in self.svd_by_key and pr.key_b in self.svd_by_key:
            out["svd_a"] = torch.from_numpy(np.asarray(self.svd_by_key[pr.key_a], dtype=np.float32))
            out["svd_b"] = torch.from_numpy(np.asarray(self.svd_by_key[pr.key_b], dtype=np.float32))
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
