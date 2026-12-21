"""Content-addressed shared embedding and baseline artifact caches for fast evaluation (`#611`).

Provides two fail-closed, atomic disk caches:
1. `SharedEmbeddingStore`: caches checkpoint x catalog audio embeddings keyed by SHA-256 of
   `(ckpt_sha256, catalog_id, catalog_track_list_sha256, arch_preset, head_set,
     short_pad_mode, use_ema, strip_untrained_trajectory, cache_schema_version, storage_dtype)`.
2. `BaselineScoreCache`: caches immutable non-encoder baseline scores / whitened views /
   precision matrices keyed by SHA-256 of `(artifact_name, input_digests, code_schema_hash,
   params, cache_schema_version)` strictly in `float32`/`float64` for <= 1e-6 parity.

All writes use temp files in the destination directory + `os.replace`. Both save and load
enforce strict finiteness (0 NaN/Inf), exact shape/dtype checks, exact track-order checks,
and file-content SHA-256 verification (failing closed on any corruption or mismatch).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("eigenrhythm.bench.eval_emb_cache")

CACHE_SCHEMA_VERSION = "eval_emb_cache_v2"
BASELINE_CACHE_SCHEMA_VERSION = "eval_baseline_cache_v1"
DEFAULT_SHARED_EMB_CACHE_SUBDIR = "eval_emb_cache"
DEFAULT_SHARED_BASELINE_CACHE_SUBDIR = "eval_baseline_cache"

_META_KEYS = frozenset({"meta_json"})


class EmbeddingCacheError(ValueError):
    """Raised fail-closed when an embedding cache entry is corrupt, non-finite, or mismatched."""


class BaselineCacheError(ValueError):
    """Raised fail-closed when a baseline score cache entry is corrupt, non-finite, or mismatched."""


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(text).strip())
    return slug.strip("._") or "artifact"


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible object deterministically to UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _normalize_json_value(val: Any) -> Any:
    """Recursively normalize Python containers (e.g. tuples -> lists) to canonical JSON-equivalent values."""
    if isinstance(val, tuple):
        return [_normalize_json_value(x) for x in val]
    if isinstance(val, list):
        return [_normalize_json_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _normalize_json_value(v) for k, v in val.items()}
    if isinstance(val, Mapping):
        return {str(k): _normalize_json_value(v) for k, v in val.items()}
    if isinstance(val, Path):
        return str(val)
    return val


def normalize_amp_dtype(amp_dtype: str) -> str:
    """Normalize an effective compute precision label to `'fp32'`, `'bf16'`, or `'fp16'`."""
    mode = str(amp_dtype or "fp32").strip().lower()
    if mode in ("fp32", "float32", "none", "off"):
        return "fp32"
    if mode in ("bf16", "bfloat16"):
        return "bf16"
    if mode in ("fp16", "float16"):
        return "fp16"
    raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}; expected 'fp32', 'bf16', or 'fp16'")


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file without loading it entirely into RAM."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def files_manifest_sha256(paths: Sequence[str | Path]) -> dict[str, str]:
    """Compute a deterministic mapping of `{name: sha256}` for read-only benchmark input files."""
    manifest: dict[str, str] = {}
    for raw_p in paths:
        p = Path(raw_p)
        key = f"{p.parent.name}/{p.name}" if p.parent.name else p.name
        if key in manifest:
            key = str(p.resolve())
        manifest[key] = file_sha256(p)
    return manifest


def track_list_sha256(
    keys: Sequence[str],
    chunk_paths: Sequence[Sequence[Path | str]] | None = None,
    *,
    header_bytes: int = 4096,
) -> str:
    """Hash ordered track keys and canonical chunk paths + file metadata/content fingerprints.

    Any reordering, insertion, deletion, directory change, or audio file content/size/mtime change
    produces a distinct SHA-256 so two different chunk dirs with identical basenames never collide.
    """
    h = hashlib.sha256()
    h.update(f"n={len(keys)}\n".encode("utf-8"))
    if chunk_paths is not None:
        if len(chunk_paths) != len(keys):
            raise ValueError(f"chunk_paths length {len(chunk_paths)} != keys length {len(keys)}")
        parent_cache: dict[Path, Path] = {}
        read_n = max(0, int(header_bytes))
        for k, cpaths in zip(keys, chunk_paths, strict=True):
            entries: list[str] = []
            for cp in cpaths:
                p = Path(cp)
                par = p.parent
                rpar = parent_cache.get(par)
                if rpar is None:
                    rpar = par.resolve()
                    parent_cache[par] = rpar
                try:
                    st = os.lstat(p)
                    if stat.S_ISLNK(st.st_mode):
                        rp = p.resolve()
                        canon = str(rp)
                        st = os.stat(rp)
                        open_p = rp
                    else:
                        canon = str(rpar / p.name)
                        open_p = p
                    head_dig = ""
                    if read_n > 0 and stat.S_ISREG(st.st_mode):
                        with open_p.open("rb") as f:
                            head_dig = hashlib.sha256(f.read(read_n)).hexdigest()[:16]
                    entries.append(f"{canon}:sz={st.st_size}:mt={st.st_mtime_ns}:hd={head_dig}")
                except OSError:
                    canon = str(rpar / p.name)
                    entries.append(f"{canon}:missing")
            h.update(f"{k}\t{len(cpaths)}\t{'|'.join(entries)}\n".encode("utf-8"))
    else:
        for k in keys:
            h.update(f"{k}\n".encode("utf-8"))
    return h.hexdigest()


def infer_arch_preset(model: Any | None = None, meta: Mapping[str, Any] | None = None) -> str:
    """Derive a canonical architecture preset identifier from a loaded model and/or checkpoint meta."""
    parts: list[str] = []
    if meta:
        fam = str(meta.get("family") or "")
        arch_v = str(meta.get("arch_version") or "")
        stem = str(meta.get("stem_type") or "")
        if fam:
            parts.append(fam)
        if arch_v and arch_v != "unknown":
            parts.append(arch_v)
        if stem:
            parts.append(f"stem={stem}")
    if model is not None and hasattr(model, "cfg"):
        cfg = model.cfg
        if not parts:
            parts.append(type(model).__name__)
        for attr in ("arch_version", "backbone_type", "d_model", "n_layers", "compact_dim", "cf_dim", "mert_dim"):
            val = getattr(cfg, attr, None)
            if val is not None:
                parts.append(f"{attr}={val}")
        parts.append(f"contig={int(bool(getattr(cfg, 'contiguous_energy_bands', False)))}")
    return ":".join(parts) if parts else "unknown_arch"


def infer_model_head_set(
    model: Any | None = None,
    *,
    save_subtokens: bool = True,
    with_teacher_heads: bool = False,
    extra_heads: Sequence[str] = (),
) -> tuple[str, ...]:
    """Derive the canonical sorted tuple of output embedding heads for a model configuration."""
    heads: set[str] = {
        "cf_emb",
        "clap2_emb",
        "mulan_emb",
        "stream_mix",
        "stream_stems",
        "stem_active",
        "dynamics",
        "trajectory",
    }
    if save_subtokens:
        heads.update({"stream_mix_k", "stream_stems_k_std", "stem_active_k"})
    if model is not None and hasattr(model, "cfg"):
        cfg = model.cfg
        if hasattr(cfg, "mert_dim") or type(model).__name__.startswith("EncoderV2"):
            heads.add("mert_emb")
        if bool(getattr(cfg, "with_acoustic_mrl_head", False)):
            heads.add("acoustic_mrl_emb")
        if bool(getattr(cfg, "use_clap2_l_head", False)):
            heads.add("clap2_l_emb")
    if with_teacher_heads:
        heads.add("teacher_heads")
    for h in extra_heads:
        if h:
            heads.add(str(h))
    return tuple(sorted(heads))


def default_shared_emb_cache_dir(data_root: str | Path) -> Path:
    """Return the default shared content-addressed embedding cache directory under `data_root`."""
    return Path(data_root) / DEFAULT_SHARED_EMB_CACHE_SUBDIR


def default_shared_baseline_cache_dir(data_root: str | Path) -> Path:
    """Return the default shared content-addressed baseline cache directory under `data_root`."""
    return Path(data_root) / DEFAULT_SHARED_BASELINE_CACHE_SUBDIR


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:10]}_{path.name}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_save_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:10]}_{path.name}")
    try:
        with tmp.open("wb") as f:
            np.savez(f, **dict(payload))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


@dataclass(frozen=True)
class EmbeddingCacheKeySpec:
    """Full canonical specification hashed to form an embedding cache key."""

    ckpt_sha256: str
    catalog_id: str
    catalog_track_list_sha256: str
    arch_preset: str
    head_set: tuple[str, ...]
    short_pad_mode: str
    use_ema: bool
    strip_untrained_trajectory: bool
    cache_schema_version: str = CACHE_SCHEMA_VERSION
    storage_dtype: str = "float16"
    amp_dtype: str = "fp32"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_sha256": str(self.ckpt_sha256),
            "catalog_id": str(self.catalog_id),
            "catalog_track_list_sha256": str(self.catalog_track_list_sha256),
            "arch_preset": str(self.arch_preset),
            "head_set": sorted(str(h) for h in self.head_set),
            "short_pad_mode": str(self.short_pad_mode),
            "use_ema": bool(self.use_ema),
            "strip_untrained_trajectory": bool(self.strip_untrained_trajectory),
            "cache_schema_version": str(self.cache_schema_version),
            "storage_dtype": str(self.storage_dtype),
            "amp_dtype": normalize_amp_dtype(self.amp_dtype),
        }

    def digest(self) -> str:
        return bytes_sha256(canonical_json_bytes(self.to_dict()))


def compute_embedding_cache_key(
    *,
    ckpt_sha256: str,
    catalog_id: str,
    catalog_track_list_sha256: str,
    arch_preset: str,
    head_set: Sequence[str],
    short_pad_mode: str,
    use_ema: bool,
    strip_untrained_trajectory: bool,
    cache_schema_version: str = CACHE_SCHEMA_VERSION,
    storage_dtype: str = "float16",
    amp_dtype: str = "fp32",
) -> tuple[str, dict[str, Any]]:
    """Compute canonical SHA-256 embedding cache key and normalized key component dict."""
    if storage_dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}; expected 'float16' or 'float32'")
    norm_amp = normalize_amp_dtype(amp_dtype)
    spec = EmbeddingCacheKeySpec(
        ckpt_sha256=ckpt_sha256,
        catalog_id=catalog_id,
        catalog_track_list_sha256=catalog_track_list_sha256,
        arch_preset=arch_preset,
        head_set=tuple(sorted(str(h) for h in head_set)),
        short_pad_mode=short_pad_mode,
        use_ema=bool(use_ema),
        strip_untrained_trajectory=bool(strip_untrained_trajectory),
        cache_schema_version=cache_schema_version,
        storage_dtype=storage_dtype,
        amp_dtype=norm_amp,
    )
    return spec.digest(), spec.to_dict()


def verify_embedding_payload(
    payload: Mapping[str, np.ndarray],
    *,
    expected_keys: Sequence[str],
    key_field: str = "keys",
    expected_shapes: Mapping[str, Sequence[int]] | None = None,
    expected_dtypes: Mapping[str, str] | None = None,
    required_heads: Sequence[str] | None = None,
) -> None:
    """Fail-closed validation of an embedding payload: finiteness, track order, shapes, dtypes."""
    if key_field not in payload:
        raise EmbeddingCacheError(f"Embedding payload missing key array '{key_field}'")
    raw_keys = np.asarray(payload[key_field])
    if raw_keys.ndim != 1:
        raise EmbeddingCacheError(f"Embedding key array '{key_field}' must be 1D, got shape {raw_keys.shape}")
    actual_keys = [str(k) for k in raw_keys.tolist()]
    exp_list = [str(k) for k in expected_keys]
    if len(actual_keys) != len(exp_list):
        raise EmbeddingCacheError(
            f"Track count mismatch in '{key_field}': got {len(actual_keys)}, expected {len(exp_list)}"
        )
    if actual_keys != exp_list:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(actual_keys, exp_list, strict=True)) if a != b),
            0,
        )
        raise EmbeddingCacheError(
            f"Track order/content mismatch in '{key_field}' at index {first_diff}: "
            f"got {actual_keys[first_diff]!r}, expected {exp_list[first_diff]!r}"
        )

    n_tracks = len(exp_list)
    if required_heads is not None:
        missing = [h for h in required_heads if h not in payload]
        if missing:
            raise EmbeddingCacheError(f"Embedding payload missing required heads: {missing}")

    if expected_shapes is not None:
        exp_names = set(expected_shapes.keys())
        got_names = set(payload.keys())
        if exp_names != got_names:
            raise EmbeddingCacheError(
                f"Embedding payload key set mismatch: missing={sorted(exp_names - got_names)}, "
                f"unexpected={sorted(got_names - exp_names)}"
            )

    for name, val in payload.items():
        arr = np.asarray(val)
        if name != key_field and name not in _META_KEYS:
            if arr.ndim < 1 or int(arr.shape[0]) != n_tracks:
                raise EmbeddingCacheError(
                    f"Array '{name}' leading dimension {arr.shape} does not match n_tracks={n_tracks}"
                )
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(arr).all():
                n_bad = int((~np.isfinite(arr)).sum())
                raise EmbeddingCacheError(
                    f"Non-finite values ({n_bad} NaN/Inf) detected in embedding array '{name}'"
                )
        if expected_shapes is not None and name in expected_shapes:
            exp_shape = tuple(int(x) for x in expected_shapes[name])
            if tuple(arr.shape) != exp_shape:
                raise EmbeddingCacheError(
                    f"Shape mismatch for '{name}': got {tuple(arr.shape)}, expected {exp_shape}"
                )
        if expected_dtypes is not None and name in expected_dtypes:
            if str(arr.dtype) != str(expected_dtypes[name]):
                raise EmbeddingCacheError(
                    f"Dtype mismatch for '{name}': got {arr.dtype}, expected {expected_dtypes[name]}"
                )


class SharedEmbeddingStore:
    """Content-addressed, atomic, fail-closed disk store for catalog embeddings."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def entry_paths(self, cache_key: str, *, catalog_id: str) -> tuple[Path, Path]:
        stem = f"{_safe_slug(catalog_id)}_{cache_key}"
        return self.cache_dir / f"{stem}.npz", self.cache_dir / f"{stem}.json"

    def save(
        self,
        cache_key: str,
        key_components: Mapping[str, Any],
        payload: Mapping[str, np.ndarray],
        *,
        expected_keys: Sequence[str],
        key_field: str = "keys",
        storage_dtype: str = "float16",
    ) -> Path:
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported storage_dtype={storage_dtype!r}")
        # Validate input payload before any cast or write.
        verify_embedding_payload(payload, expected_keys=expected_keys, key_field=key_field)

        target_np_dtype = np.float16 if storage_dtype == "float16" else np.float32
        out_payload: dict[str, np.ndarray] = {}
        for name, val in payload.items():
            arr = np.asarray(val)
            if name != key_field and name not in _META_KEYS and np.issubdtype(arr.dtype, np.floating):
                with np.errstate(over="ignore"):
                    casted = arr.astype(target_np_dtype, copy=False)
                if not np.isfinite(casted).all():
                    raise EmbeddingCacheError(
                        f"Float cast to {storage_dtype} produced non-finite values in '{name}'"
                    )
                out_payload[name] = casted
            else:
                out_payload[name] = arr

        # Re-verify final casted payload before touching disk.
        verify_embedding_payload(out_payload, expected_keys=expected_keys, key_field=key_field)

        catalog_id = str(key_components["catalog_id"])
        npz_path, meta_path = self.entry_paths(cache_key, catalog_id=catalog_id)
        _atomic_save_npz(npz_path, out_payload)
        npz_digest = file_sha256(npz_path)

        meta = {
            "cache_key": cache_key,
            "cache_schema_version": str(key_components.get("cache_schema_version", CACHE_SCHEMA_VERSION)),
            "key_components": dict(key_components),
            "key_field": key_field,
            "n_tracks": len(expected_keys),
            "track_list_sha256": str(key_components["catalog_track_list_sha256"]),
            "storage_dtype": storage_dtype,
            "shapes": {k: [int(d) for d in v.shape] for k, v in out_payload.items()},
            "dtypes": {k: str(v.dtype) for k, v in out_payload.items()},
            "npz_filename": npz_path.name,
            "npz_sha256": npz_digest,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_bytes(meta_path, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return npz_path

    def load(
        self,
        cache_key: str,
        key_components: Mapping[str, Any],
        *,
        expected_keys: Sequence[str],
        key_field: str = "keys",
        verify_npz_digest: bool = True,
    ) -> tuple[dict[str, np.ndarray], Path] | None:
        """Load and strictly verify a cached embedding entry.

        Returns `None` only when neither `.npz` nor `.json` exists (clean cache miss).
        Raises `EmbeddingCacheError` (fail closed) on any corruption, non-finite value,
        digest mismatch, shape/dtype mismatch, or track-order mismatch.
        """
        catalog_id = str(key_components["catalog_id"])
        npz_path, meta_path = self.entry_paths(cache_key, catalog_id=catalog_id)
        npz_exists = npz_path.exists()
        meta_exists = meta_path.exists()
        if not npz_exists and not meta_exists:
            return None
        if npz_exists != meta_exists:
            raise EmbeddingCacheError(
                f"Incomplete/corrupt embedding cache entry for key {cache_key[:16]}: "
                f"npz_exists={npz_exists}, meta_exists={meta_exists}"
            )

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise EmbeddingCacheError(f"Corrupt cache metadata JSON at {meta_path}: {exc}") from exc

        if not isinstance(meta, dict):
            raise EmbeddingCacheError(f"Cache metadata at {meta_path} is not a JSON object")
        if meta.get("cache_key") != cache_key:
            raise EmbeddingCacheError(
                f"Cache key mismatch in {meta_path}: got {meta.get('cache_key')!r}, expected {cache_key!r}"
            )
        if meta.get("cache_schema_version") != str(key_components.get("cache_schema_version", CACHE_SCHEMA_VERSION)):
            raise EmbeddingCacheError(
                f"Cache schema version mismatch in {meta_path}: {meta.get('cache_schema_version')!r}"
            )
        if _normalize_json_value(meta.get("key_components")) != _normalize_json_value(dict(key_components)):
            raise EmbeddingCacheError(f"Key components mismatch in {meta_path}")
        if meta.get("key_field") != key_field:
            raise EmbeddingCacheError(
                f"Key field mismatch in {meta_path}: got {meta.get('key_field')!r}, expected {key_field!r}"
            )
        if int(meta.get("n_tracks", -1)) != len(expected_keys):
            raise EmbeddingCacheError(
                f"Cached n_tracks mismatch in {meta_path}: got {meta.get('n_tracks')}, expected {len(expected_keys)}"
            )

        if verify_npz_digest:
            expected_digest = str(meta.get("npz_sha256") or "")
            if not expected_digest:
                raise EmbeddingCacheError(f"Missing npz_sha256 in {meta_path}")
            actual_digest = file_sha256(npz_path)
            if actual_digest != expected_digest:
                raise EmbeddingCacheError(
                    f"NPZ content SHA-256 mismatch at {npz_path}: got {actual_digest[:16]}, expected {expected_digest[:16]}"
                )

        try:
            with np.load(npz_path, allow_pickle=False) as z:
                payload = {k: np.asarray(z[k]) for k in z.files}
        except Exception as exc:
            raise EmbeddingCacheError(f"Corrupt NPZ archive at {npz_path}: {exc}") from exc

        verify_embedding_payload(
            payload,
            expected_keys=expected_keys,
            key_field=key_field,
            expected_shapes=meta.get("shapes"),
            expected_dtypes=meta.get("dtypes"),
        )
        return payload, npz_path

    def get_or_extract(
        self,
        *,
        ckpt_sha256: str,
        catalog_id: str,
        keys: Sequence[str],
        chunk_paths: Sequence[Sequence[Path | str]] | None,
        arch_preset: str,
        head_set: Sequence[str],
        short_pad_mode: str,
        use_ema: bool,
        strip_untrained_trajectory: bool,
        extract_fn: Callable[[], Mapping[str, np.ndarray]],
        key_field: str = "keys",
        storage_dtype: str = "float16",
        amp_dtype: str = "fp32",
        cache_schema_version: str = CACHE_SCHEMA_VERSION,
        enabled: bool = True,
        out_npz_if_disabled: Path | None = None,
    ) -> tuple[dict[str, np.ndarray], Path | None, bool]:
        """Return `(payload, npz_path, cache_hit)` from shared cache or extract & save atomically."""
        tlist_sha = track_list_sha256(keys, chunk_paths)
        cache_key, components = compute_embedding_cache_key(
            ckpt_sha256=ckpt_sha256,
            catalog_id=catalog_id,
            catalog_track_list_sha256=tlist_sha,
            arch_preset=arch_preset,
            head_set=head_set,
            short_pad_mode=short_pad_mode,
            use_ema=use_ema,
            strip_untrained_trajectory=strip_untrained_trajectory,
            cache_schema_version=cache_schema_version,
            storage_dtype=storage_dtype,
            amp_dtype=amp_dtype,
        )
        if enabled:
            hit = self.load(cache_key, components, expected_keys=keys, key_field=key_field)
            if hit is not None:
                payload, npz_path = hit
                log.info(
                    "Embedding cache HIT [%s] key=%s -> %s (%d tracks)",
                    catalog_id,
                    cache_key[:12],
                    npz_path,
                    len(keys),
                )
                return payload, npz_path, True

        log.info(
            "Embedding cache %s [%s] key=%s -> extracting %d tracks",
            "MISS" if enabled else "BYPASSED",
            catalog_id,
            cache_key[:12],
            len(keys),
        )
        raw_payload = dict(extract_fn())
        verify_embedding_payload(raw_payload, expected_keys=keys, key_field=key_field)
        if enabled:
            npz_path = self.save(
                cache_key,
                components,
                raw_payload,
                expected_keys=keys,
                key_field=key_field,
                storage_dtype=storage_dtype,
            )
            return raw_payload, npz_path, False

        if out_npz_if_disabled is not None:
            _atomic_save_npz(out_npz_if_disabled, raw_payload)
        return raw_payload, out_npz_if_disabled, False


def compute_baseline_cache_key(
    *,
    artifact_name: str,
    input_digests: Mapping[str, str],
    code_schema_hash: str,
    params: Mapping[str, Any] | None = None,
    cache_schema_version: str = BASELINE_CACHE_SCHEMA_VERSION,
) -> tuple[str, dict[str, Any]]:
    """Compute canonical SHA-256 cache key for an immutable non-encoder baseline artifact."""
    components = {
        "artifact_name": str(artifact_name),
        "input_digests": {str(k): str(v) for k, v in sorted(input_digests.items())},
        "code_schema_hash": str(code_schema_hash),
        "params": _normalize_json_value(dict(params)) if params is not None else {},
        "cache_schema_version": str(cache_schema_version),
    }
    return bytes_sha256(canonical_json_bytes(components)), components


class BaselineScoreCache:
    """Content-addressed immutable cache for non-encoder baselines, views, and precisions.

    Stores arrays strictly without lossy float16 downcasting so cached hits match reference
    computations within <= 1e-6 (typically exact 0.0 bit-identical float32).
    """

    def __init__(self, cache_dir: str | Path, *, enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = bool(enabled)

    def entry_paths(self, artifact_name: str, cache_key: str) -> tuple[Path, Path]:
        stem = f"{_safe_slug(artifact_name)}_{cache_key}"
        return self.cache_dir / f"{stem}.npz", self.cache_dir / f"{stem}.json"

    @staticmethod
    def _verify_arrays(
        arrays: Mapping[str, np.ndarray],
        *,
        expected_shapes: Mapping[str, Sequence[int]] | None = None,
        expected_dtypes: Mapping[str, str] | None = None,
    ) -> None:
        if expected_shapes is not None:
            exp_names = set(expected_shapes.keys())
            got_names = set(arrays.keys())
            if exp_names != got_names:
                raise BaselineCacheError(
                    f"Baseline cache array key mismatch: missing={sorted(exp_names - got_names)}, "
                    f"unexpected={sorted(got_names - exp_names)}"
                )
        for name, val in arrays.items():
            arr = np.asarray(val)
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                n_bad = int((~np.isfinite(arr)).sum())
                raise BaselineCacheError(
                    f"Non-finite values ({n_bad} NaN/Inf) detected in baseline cache array '{name}'"
                )
            if expected_shapes is not None and name in expected_shapes:
                exp_shape = tuple(int(d) for d in expected_shapes[name])
                if tuple(arr.shape) != exp_shape:
                    raise BaselineCacheError(
                        f"Shape mismatch for baseline array '{name}': got {tuple(arr.shape)}, expected {exp_shape}"
                    )
            if expected_dtypes is not None and name in expected_dtypes:
                if str(arr.dtype) != str(expected_dtypes[name]):
                    raise BaselineCacheError(
                        f"Dtype mismatch for baseline array '{name}': got {arr.dtype}, expected {expected_dtypes[name]}"
                    )

    def load(
        self,
        *,
        artifact_name: str,
        input_digests: Mapping[str, str],
        code_schema_hash: str,
        params: Mapping[str, Any] | None = None,
        verify_npz_digest: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
        if not self.enabled:
            return None
        cache_key, components = compute_baseline_cache_key(
            artifact_name=artifact_name,
            input_digests=input_digests,
            code_schema_hash=code_schema_hash,
            params=params,
        )
        npz_path, meta_path = self.entry_paths(artifact_name, cache_key)
        npz_exists = npz_path.exists()
        meta_exists = meta_path.exists()
        if not npz_exists and not meta_exists:
            return None
        if npz_exists != meta_exists:
            raise BaselineCacheError(
                f"Incomplete/corrupt baseline cache entry '{artifact_name}' ({cache_key[:12]}): "
                f"npz_exists={npz_exists}, meta_exists={meta_exists}"
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BaselineCacheError(f"Corrupt baseline metadata JSON at {meta_path}: {exc}") from exc
        if meta.get("cache_key") != cache_key or _normalize_json_value(meta.get("key_components")) != _normalize_json_value(components):
            raise BaselineCacheError(f"Baseline cache key/component mismatch at {meta_path}")
        if verify_npz_digest:
            exp_dig = str(meta.get("npz_sha256") or "")
            if not exp_dig or file_sha256(npz_path) != exp_dig:
                raise BaselineCacheError(f"Baseline NPZ SHA-256 mismatch at {npz_path}")
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                arrays = {k: np.asarray(z[k]) for k in z.files}
        except Exception as exc:
            raise BaselineCacheError(f"Corrupt baseline NPZ archive at {npz_path}: {exc}") from exc
        self._verify_arrays(arrays, expected_shapes=meta.get("shapes"), expected_dtypes=meta.get("dtypes"))
        extra_meta = dict(meta.get("extra_meta") or {})
        log.info("Baseline cache HIT [%s] key=%s -> %s", artifact_name, cache_key[:12], npz_path.name)
        return arrays, extra_meta

    def save(
        self,
        *,
        artifact_name: str,
        input_digests: Mapping[str, str],
        code_schema_hash: str,
        arrays: Mapping[str, np.ndarray],
        params: Mapping[str, Any] | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> Path | None:
        if not self.enabled:
            return None
        norm_arrays = {str(k): np.asarray(v) for k, v in arrays.items()}
        self._verify_arrays(norm_arrays)
        cache_key, components = compute_baseline_cache_key(
            artifact_name=artifact_name,
            input_digests=input_digests,
            code_schema_hash=code_schema_hash,
            params=params,
        )
        npz_path, meta_path = self.entry_paths(artifact_name, cache_key)
        _atomic_save_npz(npz_path, norm_arrays)
        npz_digest = file_sha256(npz_path)
        meta = {
            "cache_key": cache_key,
            "cache_schema_version": BASELINE_CACHE_SCHEMA_VERSION,
            "key_components": components,
            "shapes": {k: [int(d) for d in v.shape] for k, v in norm_arrays.items()},
            "dtypes": {k: str(v.dtype) for k, v in norm_arrays.items()},
            "npz_filename": npz_path.name,
            "npz_sha256": npz_digest,
            "extra_meta": dict(extra_meta) if extra_meta is not None else {},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_bytes(meta_path, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        log.info("Baseline cache SAVE [%s] key=%s -> %s", artifact_name, cache_key[:12], npz_path.name)
        return npz_path
