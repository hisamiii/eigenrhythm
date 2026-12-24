#!/usr/bin/env python3
"""Build a unified, deduplicated, zero-leakage 700k audio lake manifest across all tar prefixes.

Joins candidate tar files from:
  - `raw_audio_731` (full-length harvest, highest priority)
  - `raw_audio_788_netlabels` (full-length netlabel harvest)
  - `wave3_pack/audio_shards`
  - `wave3_vocal_boost/audio_shards`
  - `wave4_expansion/audio_shards`
  - `wave0_previews` (500k 30s previews, lowest priority when full-length exists)

Zero network required when scanning local directories or pre-listed HF file lists.
Strictly read-only on `data/` and never touches `final_test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Iterable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from eigenrhythm.data.zero_leakage_blocklist import (  # noqa: E402
    ZeroLeakageBlocklist,
    align_final_test_artist_ids_to_catalog,
    canonical_catalog_meta,
)
from eigenrhythm.harvest.leakage_gate import ZeroLeakageViolationError  # noqa: E402
from eigenrhythm.taste_xfmr.data_packer import CatalogManifestIndex  # noqa: E402

HF_REPO_DEFAULT = "hisamiii/eigenrhythm-cache"

# Ordered highest -> lowest quality priority when the same track stem appears in multiple sources.
LAKE_SOURCE_PRIORITY: tuple[tuple[str, int], ...] = (
    ("raw_audio_731", 100),
    ("raw_audio_788_netlabels", 95),
    ("wave3_pack/audio_shards", 80),
    ("wave3_vocal_boost/audio_shards", 75),
    ("wave4_expansion/audio_shards", 70),
    ("wave0_previews", 20),
)

LAKE_TAR_PREFIXES: tuple[str, ...] = tuple(p for p, _ in LAKE_SOURCE_PRIORITY)
_PREFIX_PRIORITY: dict[str, int] = dict(LAKE_SOURCE_PRIORITY)

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".opus", ".flac", ".wav", ".mp3", ".m4a", ".ogg", ".aac"})


def classify_tar_source(rel_path: str) -> tuple[str, int] | None:
    """Return `(source_prefix, priority)` for a tar path, or `None` if unrecognized."""
    norm = str(rel_path).strip().lstrip("./").replace("\\", "/")
    for prefix, prio in LAKE_SOURCE_PRIORITY:
        if norm.startswith(prefix + "/") or norm == prefix:
            return prefix, prio
    return None


def filter_and_order_lake_tars(paths: Iterable[str]) -> list[dict[str, Any]]:
    """Filter repo/local paths to recognized lake audio tars sorted deterministically."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in paths:
        norm = str(raw).strip().replace("\\", "/")
        if not norm.endswith(".tar") or norm in seen:
            continue
        cls_info = classify_tar_source(norm)
        if cls_info is None:
            continue
        prefix, prio = cls_info
        seen.add(norm)
        out.append({"tar_path": norm, "source_prefix": prefix, "priority": prio})
    out.sort(key=lambda r: (-int(r["priority"]), str(r["tar_path"])))
    return out


def join_lake_entries(
    entries: Iterable[Mapping[str, Any]],
    *,
    blocklist: ZeroLeakageBlocklist | None = None,
    require_artist_identity: bool = True,
    raise_on_violation: bool = False,
    fail_on_empty: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate lake track entries by canonical stem/id preferring highest source priority.

    Optionally enforces `ZeroLeakageBlocklist` fail-closed.
    """
    best_by_key: dict[str, dict[str, Any]] = {}
    stats: dict[str, int] = {
        "seen": 0,
        "kept": 0,
        "dedup_replaced": 0,
        "dedup_skipped": 0,
        "dropped_blocked": 0,
        "dropped_missing_artist": 0,
    }
    block_reasons: dict[str, int] = {}

    for rec in entries:
        stats["seen"] += 1
        stem = str(rec.get("stem") or rec.get("candidate_id") or rec.get("track_id") or "").strip()
        if not stem:
            continue
        source_prefix = str(rec.get("source_prefix") or "")
        prio = int(rec.get("priority", _PREFIX_PRIORITY.get(source_prefix, 0)))

        if blocklist is not None:
            artist_raw = str(rec.get("artist") or rec.get("norm_artist") or "").strip()
            has_id_anchor = bool(
                str(rec.get("artist_mbid") or "").strip()
                or str(rec.get("deezer_artist_id") or "").strip()
                or str(rec.get("itunes_artist_id") or "").strip()
                or rec.get("catalog_artist_id") is not None
            )
            if require_artist_identity and not artist_raw and not has_id_anchor:
                stats["dropped_missing_artist"] += 1
                block_reasons["missing_artist_identity_fail_closed"] = (
                    block_reasons.get("missing_artist_identity_fail_closed", 0) + 1
                )
                if raise_on_violation:
                    raise ZeroLeakageViolationError(
                        f"FAIL-CLOSED lake join missing artist identity for stem={stem}"
                    )
                continue

            cm = canonical_catalog_meta(rec)
            t_idx = int(rec["catalog_idx"]) if rec.get("catalog_idx") is not None else None
            a_id = int(rec["catalog_artist_id"]) if rec.get("catalog_artist_id") is not None else None
            blocked, reason = blocklist.is_track_blocked(track_idx=t_idx, artist_id=a_id, meta=cm)
            if blocked:
                stats["dropped_blocked"] += 1
                block_reasons[reason] = block_reasons.get(reason, 0) + 1
                if raise_on_violation:
                    raise ZeroLeakageViolationError(
                        f"FAIL-CLOSED lake join blocked stem={stem} reason={reason}"
                    )
                continue

        is_full = source_prefix != "wave0_previews"
        row = {
            "stem": stem,
            "tar_path": str(rec.get("tar_path") or ""),
            "archive_member": str(rec.get("archive_member") or ""),
            "source_prefix": source_prefix,
            "priority": prio,
            "is_full_length": bool(rec.get("is_full_length", is_full)),
            "duration_s": float(rec.get("duration_s") or 0.0),
            "artist": str(rec.get("artist") or ""),
            "title": str(rec.get("title") or ""),
            "catalog_idx": rec.get("catalog_idx"),
            "catalog_artist_id": rec.get("catalog_artist_id"),
            "deezer_track_id": str(rec.get("deezer_track_id") or ""),
            "itunes_track_id": str(rec.get("itunes_track_id") or ""),
            "recording_mbid": str(rec.get("recording_mbid") or ""),
            "artist_mbid": str(rec.get("artist_mbid") or ""),
        }
        prev = best_by_key.get(stem)
        if prev is None:
            best_by_key[stem] = row
        elif (int(row["priority"]), float(row["duration_s"]), row["tar_path"]) > (
            int(prev["priority"]),
            float(prev["duration_s"]),
            prev["tar_path"],
        ):
            best_by_key[stem] = row
            stats["dedup_replaced"] += 1
        else:
            stats["dedup_skipped"] += 1

    kept_rows = sorted(best_by_key.values(), key=lambda r: (-int(r["priority"]), str(r["stem"])))
    stats["kept"] = len(kept_rows)
    by_source: dict[str, int] = {}
    for r in kept_rows:
        sp = str(r["source_prefix"])
        by_source[sp] = by_source.get(sp, 0) + 1

    zero_overlap_ok = bool(blocklist is not None and stats["kept"] > 0 and stats["dropped_blocked"] >= 0)
    report = {
        "stats": stats,
        "counts_by_source": by_source,
        "block_reasons": block_reasons,
        "zero_overlap_verified": zero_overlap_ok,
        "n_tars_referenced": len({r["tar_path"] for r in kept_rows if r["tar_path"]}),
    }
    if fail_on_empty and stats["kept"] == 0:
        raise RuntimeError(
            f"FAIL-CLOSED: 0 kept lake entries (seen={stats['seen']}, dropped_blocked={stats['dropped_blocked']}, "
            f"dropped_missing_artist={stats['dropped_missing_artist']}); refusing vacuous zero_overlap_verified"
        )
    return kept_rows, report


def _index_manifest_dict(doc: Mapping[str, Any], out: dict[str, dict[str, Any]]) -> None:
    """Merge track metadata from an internal `manifest.json` or external `.tar.json` sidecar into `out`."""
    def _merge(key: str, meta: Mapping[str, Any]) -> None:
        k = str(key).strip()
        if not k:
            return
        cur = out.get(k)
        if cur is None:
            out[k] = dict(meta)
        else:
            for mk, mv in meta.items():
                if mv not in (None, "", []):
                    cur.setdefault(mk, mv)

    for list_key in ("tracks", "items", "members", "entries"):
        rows = doc.get(list_key)
        if isinstance(rows, list):
            for t in rows:
                if not isinstance(t, Mapping):
                    continue
                arc = str(t.get("arcname") or t.get("archive_member") or "").strip()
                if arc:
                    _merge(Path(arc).stem, t)
                for id_k in ("stem", "candidate_id", "track_id"):
                    val = str(t.get(id_k) or "").strip()
                    if val:
                        _merge(val, t)
                        if ":" in val:
                            _merge(val.split(":", 1)[1], t)

    for map_key in ("track_meta", "by_stem", "metadata"):
        mapping = doc.get(map_key)
        if isinstance(mapping, Mapping):
            for k, v in mapping.items():
                if isinstance(v, Mapping):
                    _merge(str(k), v)


def _find_sidecar_json(tar_path: Path) -> Path | None:
    """Locate external `.tar.json` (preferred) or `.json` sidecar adjacent to `tar_path`."""
    p_tar_json = Path(f"{tar_path}.json")
    if p_tar_json.is_file():
        return p_tar_json
    p_json = tar_path.with_suffix(".json")
    if p_json != tar_path and p_json.is_file():
        return p_json
    return None


def scan_local_tar_members(tar_path: Path, *, source_prefix: str) -> list[dict[str, Any]]:
    """Stream tar headers (without extracting audio bytes into RAM) to index members + internal/sidecar manifests."""
    entries: list[dict[str, Any]] = []
    manifest_meta: dict[str, dict[str, Any]] = {}
    audio_members: list[str] = []

    # 1. Load external `.tar.json` sidecar if present (e.g. wave0_previews / harvest_731 commit sidecars)
    sidecar_p = _find_sidecar_json(tar_path)
    if sidecar_p is not None:
        sidecar_doc = json.loads(sidecar_p.read_text(encoding="utf-8"))
        if isinstance(sidecar_doc, Mapping):
            exp_bytes = sidecar_doc.get("tar_bytes")
            if exp_bytes is not None and tar_path.is_file():
                actual_bytes = int(tar_path.stat().st_size)
                if int(exp_bytes) != actual_bytes:
                    raise RuntimeError(
                        f"FAIL-CLOSED: sidecar {sidecar_p.name} tar_bytes={exp_bytes} != actual {actual_bytes}"
                    )
            _index_manifest_dict(sidecar_doc, manifest_meta)

    # 2. Stream tar headers & merge internal `manifest.json`
    with tarfile.open(tar_path, "r") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            name = mem.name
            if Path(name).name == "manifest.json":
                fh = tf.extractfile(mem)
                if fh is not None:
                    man = json.loads(fh.read().decode("utf-8"))
                    if isinstance(man, Mapping):
                        _index_manifest_dict(man, manifest_meta)
                continue
            if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                audio_members.append(name)

    prio = _PREFIX_PRIORITY.get(source_prefix, 0)
    for mname in audio_members:
        stem = Path(mname).stem
        tmeta = manifest_meta.get(stem) or {}
        entries.append(
            {
                "stem": stem,
                "tar_path": str(tar_path),
                "archive_member": mname,
                "source_prefix": source_prefix,
                "priority": prio,
                "is_full_length": source_prefix != "wave0_previews" and not bool(tmeta.get("cropped_to_30s", False)),
                "duration_s": float(tmeta.get("duration_s") or 0.0),
                "artist": str(tmeta.get("artist") or tmeta.get("artist_name") or ""),
                "title": str(tmeta.get("title") or tmeta.get("track_name") or ""),
                "catalog_idx": tmeta.get("catalog_idx"),
                "catalog_artist_id": tmeta.get("catalog_artist_id"),
                "deezer_track_id": str(tmeta.get("deezer_track_id") or ""),
                "deezer_artist_id": str(tmeta.get("deezer_artist_id") or ""),
                "itunes_track_id": str(tmeta.get("itunes_track_id") or ""),
                "itunes_artist_id": str(tmeta.get("itunes_artist_id") or ""),
                "recording_mbid": str(tmeta.get("recording_mbid") or ""),
                "artist_mbid": str(tmeta.get("artist_mbid") or ""),
            }
        )
    return entries


def align_lake_blocklist_to_catalog(
    blocklist: ZeroLeakageBlocklist,
    *,
    data_dir: Path,
    lb_dir: Path | None = None,
    catalog_emb_dir: Path | None = None,
    wave34_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Align `blocklist.final_test_artist_ids` / `val_artist_ids` to current catalog artist ID space."""
    if not blocklist.final_test_artist_ids and not blocklist.val_artist_ids:
        return {"aligned": False, "reason": "no_s2026_artist_ids_present"}
    if blocklist.artist_id_space_aligned:
        return {"aligned": True, "already_aligned": True}

    emb_dir = catalog_emb_dir or (data_dir / "wave4_v231_polish_embeddings")
    order_manifest = emb_dir / "manifest.json"
    if wave34_manifest_path is None and lb_dir is not None:
        wave34_manifest_path = lb_dir / "stage2_wide_pairs/wave34_train_manifest.json"

    if not order_manifest.is_file():
        raise FileNotFoundError(
            f"FAIL-CLOSED: cannot align final_test_artist_ids without catalog manifest {order_manifest}"
        )
    if wave34_manifest_path is None or not wave34_manifest_path.is_file():
        raise FileNotFoundError(
            f"FAIL-CLOSED: cannot align final_test_artist_ids without wave34 manifest {wave34_manifest_path}"
        )

    meta_paths = [
        p
        for p in (
            data_dir / "wave3_dataprep/wave3_audio_manifest.jsonl",
            data_dir / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl",
            data_dir / "wave4_expansion/wave4_manifest.jsonl",
        )
        if p.is_file()
    ]
    clean_mask = data_dir / "wave3_hygiene/wave3_audio_clean_mask.json"
    cat_idx = CatalogManifestIndex.from_manifests(
        meta_paths,
        order_manifest=order_manifest,
        clean_mask_json=clean_mask if clean_mask.is_file() else None,
        catalog_name="wave4_v231_polish",
    )
    return align_final_test_artist_ids_to_catalog(
        blocklist,
        cat_idx.artist_ids,
        wave34_manifest_path=wave34_manifest_path,
    )


def write_lake_manifest(
    tars: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    report: dict[str, Any],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "eigenrhythm_700k_lake_manifest_v1",
        "tar_prefixes": list(LAKE_TAR_PREFIXES),
        "tars": tars,
        "report": report,
        "tracks": rows,
    }
    raw = json.dumps(payload, indent=2).encode("utf-8")
    payload_sha = hashlib.sha256(raw).hexdigest()
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(out_path)
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(f"{payload_sha}  {out_path.name}\n", encoding="utf-8")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build unified 700k audio lake manifest across all tar prefixes.")
    p.add_argument("--hf-repo", type=str, default=HF_REPO_DEFAULT)
    p.add_argument("--local-tar-root", type=Path, default=None, help="Optional local root containing lake prefix dirs.")
    p.add_argument("--tar-list-json", type=Path, default=None, help="Optional JSON list of tar paths (offline mode).")
    p.add_argument("--data-dir", type=Path, default=None, help="Optional data dir to build ZeroLeakageBlocklist.")
    p.add_argument("--lb-dir", type=Path, default=None)
    p.add_argument("--catalog-emb-dir", type=Path, default=None, help="Catalog embeddings dir for artist-ID alignment.")
    p.add_argument("--wave34-manifest", type=Path, default=None, help="wave34_train_manifest.json for artist-ID alignment.")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--scan-local-members", action="store_true", help="Scan local tar headers without extracting bytes.")
    p.add_argument(
        "--allow-tar-list-only",
        action="store_true",
        help="Allow emitting a tar-list manifest with 0 scanned track rows (sets zero_overlap_verified=False).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tar_list_json is not None:
        raw_paths = json.loads(args.tar_list_json.read_text(encoding="utf-8"))
        tars = filter_and_order_lake_tars(raw_paths)
    elif args.local_tar_root is not None:
        root = args.local_tar_root.resolve()
        rel_paths = [str(p.relative_to(root)) for p in root.rglob("*.tar")]
        tars = filter_and_order_lake_tars(rel_paths)
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        all_files = api.list_repo_files(args.hf_repo, repo_type="dataset")
        tars = filter_and_order_lake_tars(all_files)

    blocklist = None
    align_info: dict[str, Any] | None = None
    if args.data_dir is not None:
        blocklist = ZeroLeakageBlocklist.from_data_dir(
            args.data_dir,
            lb_dir=args.lb_dir,
            require_sealed_mpd=True,
            require_s2026_final_test=args.lb_dir is not None,
        )
        if blocklist.final_test_artist_ids or blocklist.val_artist_ids:
            align_info = align_lake_blocklist_to_catalog(
                blocklist,
                data_dir=args.data_dir,
                lb_dir=args.lb_dir,
                catalog_emb_dir=args.catalog_emb_dir,
                wave34_manifest_path=args.wave34_manifest,
            )

    entries: list[dict[str, Any]] = []
    if args.scan_local_members and args.local_tar_root is not None:
        root = args.local_tar_root.resolve()
        for tinfo in tars:
            entries.extend(scan_local_tar_members(root / tinfo["tar_path"], source_prefix=tinfo["source_prefix"]))

    fail_on_empty = bool(args.scan_local_members or not args.allow_tar_list_only)
    rows, report = join_lake_entries(entries, blocklist=blocklist, fail_on_empty=fail_on_empty)
    report["n_tars_indexed"] = len(tars)
    report["artist_id_alignment"] = align_info
    report["tars_by_source"] = {}
    for tinfo in tars:
        sp = tinfo["source_prefix"]
        report["tars_by_source"][sp] = report["tars_by_source"].get(sp, 0) + 1

    write_lake_manifest(tars, rows, report, args.out_json)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
