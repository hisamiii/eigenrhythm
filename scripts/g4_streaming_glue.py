#!/usr/bin/env python3
"""#1020 section 4.3/4.4 + #1026 G1: streaming Drive API v3 shard glue for the G4 generational run.

Pipeline per tar (zero idle CU, bounded /content peak <= 130 GiB):
  list tars (Drive API v3) -> stream-download 1 tar to disk (Range resume, md5+size verified)
  -> write per-tar slice manifest (contiguous global slot range) -> append-extract compact
  v3_aspects + AuT vocal targets into the shared store -> delete the tar immediately
  -> upload compact outputs + resume state (periodic full backup) via Drive API v3.

Hard rules: Drive API v3 only (NEVER rclone), fail-closed on unverified downloads, G1
metadata-leakage exclusion of unverified Jamendo ids until audited.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

G1_JAMENDO_LEAK_PREFIXES: tuple[str, ...] = ("jamendo_full:", "jamendo:", "jamendo_")
DEFAULT_PEAK_CEILING_BYTES = 130 * 1024**3  # section 4.3: /content peak ceiling 130 GiB


# ---------------------------------------------------------------------------
# G1 metadata-leakage exclusion filter
# ---------------------------------------------------------------------------


def apply_g1_exclusion(
    tracks: Iterable[dict[str, Any]],
    *,
    audited_stems: Iterable[str] | None = None,
    leak_prefixes: tuple[str, ...] = G1_JAMENDO_LEAK_PREFIXES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """G1: drop metadata-leakage-risk tracks (unverified Jamendo ids) until audited.

    Fail-closed: a track whose `source_prefix` starts with a Jamendo leak prefix is kept ONLY
    when its stem is explicitly listed in `audited_stems`. Returns (kept, dropped).
    """
    audited = {str(s) for s in (audited_stems or ())}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for trk in tracks:
        prefix = str(trk.get("source_prefix") or "")
        stem = str(trk.get("stem") or "")
        if any(prefix.startswith(p) for p in leak_prefixes) and stem not in audited:
            dropped.append(trk)
        else:
            kept.append(trk)
    return kept, dropped


def load_and_filter_lake_manifest(
    lake_manifest_path: Path,
    *,
    require_zero_overlap_verified: bool = True,
    audited_stems: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Load a lake manifest, fail-closed on zero_overlap_verified, then apply the G1 filter.

    Returns (kept_tracks, report, dropped_tracks).
    """
    doc = json.loads(Path(lake_manifest_path).read_text(encoding="utf-8"))
    report = dict(doc.get("report") or {})
    zoov = report.get("zero_overlap_verified")
    if zoov is False or (require_zero_overlap_verified and zoov is not True):
        raise RuntimeError(
            f"FAIL-CLOSED G1: lake manifest {lake_manifest_path} has zero_overlap_verified={zoov!r}"
        )
    tracks = list(doc.get("tracks") or [])
    if not tracks:
        raise RuntimeError(f"FAIL-CLOSED G1: lake manifest {lake_manifest_path} has 0 tracks")
    kept, dropped = apply_g1_exclusion(tracks, audited_stems=audited_stems)
    if not kept:
        raise RuntimeError(f"FAIL-CLOSED G1: G1 exclusion removed all {len(tracks)} tracks")
    return kept, report, dropped


# ---------------------------------------------------------------------------
# Resume state (glue level: tar completion + global slot assignment)
# ---------------------------------------------------------------------------


def load_glue_state(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"completed_tars": [], "slot_map": {}, "next_slot": 0, "total_slots": 0}
    st = json.loads(p.read_text(encoding="utf-8"))
    for key, default in (("completed_tars", []), ("slot_map", {}), ("next_slot", 0), ("total_slots", 0)):
        st.setdefault(key, default)
    return st


def save_glue_state(path: Path, state: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / (p.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(p)


def plan_tar_slices(
    kept_tracks: list[dict[str, Any]],
    *,
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Group kept tracks by tar and assign contiguous global slot ranges (stable across resumes).

    Returns one slice descriptor per tar: {tar_path, tracks, slot_offset, n_slots}.
    Slot assignment is persisted in `state["slot_map"]` (stem -> global slot) so a resumed run
    reproduces identical offsets; new tars continue from state["next_slot"].
    """
    slot_map: dict[str, int] = {str(k): int(v) for k, v in (state.get("slot_map") or {}).items()}
    next_slot = int(state.get("next_slot") or 0)
    by_tar: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for trk in kept_tracks:
        tref = str(trk.get("tar_path") or "").strip()
        if not tref:
            raise RuntimeError(f"FAIL-CLOSED: track {trk.get('stem')} missing tar_path")
        if tref not in by_tar:
            by_tar[tref] = []
            order.append(tref)
        by_tar[tref].append(trk)

    slices: list[dict[str, Any]] = []
    for tref in order:
        trks = by_tar[tref]
        stems = [str(t["stem"]) for t in trks]
        if all(s in slot_map for s in stems):
            slots = [slot_map[s] for s in stems]
            slot_offset = min(slots)
            if slots != list(range(slot_offset, slot_offset + len(slots))):
                raise RuntimeError(f"FAIL-CLOSED: persisted slot map for tar {tref} is not contiguous")
        else:
            slot_offset = next_slot
            for s in stems:
                if s in slot_map:
                    raise RuntimeError(f"FAIL-CLOSED: partial slot assignment for tar {tref} (stem {s})")
                slot_map[s] = next_slot
                next_slot += 1
        slices.append({"tar_path": tref, "tracks": trks, "slot_offset": slot_offset, "n_slots": len(trks)})
    state["slot_map"] = slot_map
    state["next_slot"] = next_slot
    state["total_slots"] = next_slot
    return slices


def write_slice_manifest(
    slice_desc: dict[str, Any],
    *,
    report: dict[str, Any],
    local_tar_path: Path,
    out_path: Path,
) -> Path:
    """Write the per-tar slice manifest consumed by the append-mode extractors.

    Track tar_path entries are rewritten to the local streamed tar so the extractors resolve it
    directly (no HF, no rclone).
    """
    tracks = []
    for trk in slice_desc["tracks"]:
        t = dict(trk)
        t["tar_path"] = str(local_tar_path)
        tracks.append(t)
    doc = {"report": dict(report), "tracks": tracks}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Default subprocess runners (real Colab path) — injectable fakes in tests
# ---------------------------------------------------------------------------


def make_subprocess_aspect_runner(
    *,
    store_dir: Path,
    resume_npz: Path,
    catalog_manifest: Path | None = None,
    extra_args: list[str] | None = None,
    python: str | None = None,
) -> Callable[[Path, int, int], dict[str, Any]]:
    """Default aspect-slice runner: append-mode extract_731_v3_stores_v6e1.py invocation."""
    py = python or sys.executable
    extra = list(extra_args or [])

    def _run(slice_manifest: Path, slot_offset: int, total_slots: int) -> dict[str, Any]:
        cmd = [
            py, str(SCRIPTS_DIR / "extract_731_v3_stores_v6e1.py"),
            "--lake-manifest", str(slice_manifest),
            "--out-dir", str(store_dir),
            "--slot-offset", str(slot_offset),
            "--total-slots", str(total_slots),
            "--resume-state", str(resume_npz),
            "--require-zero-overlap-verified",
            *extra,
        ]
        if catalog_manifest is not None:
            cmd += ["--catalog-manifest", str(catalog_manifest)]
        subprocess.run(cmd, check=True)
        summary_p = Path(store_dir) / "extract_731_summary.json"
        return json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {"status": "ok"}

    return _run


def make_subprocess_aut_runner(
    *,
    store_dir: Path,
    resume_npz: Path,
    extra_args: list[str] | None = None,
    python: str | None = None,
) -> Callable[[Path, int, int], dict[str, Any]]:
    """Default AuT-slice runner: append-mode extract_aut_vocal_teachers.py invocation."""
    py = python or sys.executable
    extra = list(extra_args or [])
    out_dir = Path(store_dir) / "aut_teachers"

    def _run(slice_manifest: Path, slot_offset: int, total_slots: int) -> dict[str, Any]:
        cmd = [
            py, str(SCRIPTS_DIR / "extract_aut_vocal_teachers.py"),
            "--lake-manifest", str(slice_manifest),
            "--out-dir", str(out_dir),
            "--n-items", str(total_slots),
            "--slot-offset", str(slot_offset),
            "--resume-state", str(resume_npz),
            "--require-zero-overlap-verified",
            *extra,
        ]
        subprocess.run(cmd, check=True)
        summary_p = out_dir / "aut_summary.json"
        return json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {"status": "ok"}

    return _run


# ---------------------------------------------------------------------------
# Streaming shard loop (section 4.3)
# ---------------------------------------------------------------------------


def _tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


def run_streaming_shard_loop(
    *,
    client: Any,
    tar_folder_id: str,
    out_folder_id: str,
    work_dir: Path,
    store_dir: Path,
    lake_manifest_path: Path,
    glue_state_path: Path,
    aspect_runner: Callable[[Path, int, int], dict[str, Any]],
    aut_runner: Callable[[Path, int, int], dict[str, Any]] | None = None,
    catalog_manifest_path: Path | None = None,
    audited_stems: Iterable[str] | None = None,
    backup_every: int = 8,
    peak_ceiling_bytes: int = DEFAULT_PEAK_CEILING_BYTES,
    remote_prefix: str = "g4_stream",
    require_zero_overlap_verified: bool = True,
) -> dict[str, Any]:
    """Section 4.3 loop: download 1 tar -> append-extract aspects + AuT -> delete tar -> backup.

    `client` must provide Drive API v3 `list_files`, `download_to_file`, `upload_file_verified`.
    Runners receive (slice_manifest_path, slot_offset, total_slots) and must append into the
    shared store. Resume: completed tars are skipped; slot offsets come from the persisted state.
    """
    t0 = time.monotonic()
    work_dir = Path(work_dir)
    store_dir = Path(store_dir)
    tmp_tar_dir = work_dir / "tars"
    slice_dir = work_dir / "slice_manifests"
    tmp_tar_dir.mkdir(parents=True, exist_ok=True)
    slice_dir.mkdir(parents=True, exist_ok=True)
    store_dir.mkdir(parents=True, exist_ok=True)

    kept, report, dropped = load_and_filter_lake_manifest(
        Path(lake_manifest_path),
        require_zero_overlap_verified=require_zero_overlap_verified,
        audited_stems=audited_stems,
    )
    state = load_glue_state(Path(glue_state_path))
    slices = plan_tar_slices(kept, state=state)
    total_slots = int(state["total_slots"])
    completed = set(str(x) for x in state.get("completed_tars") or [])
    save_glue_state(Path(glue_state_path), state)

    # Map Drive file names -> ids; fail closed if a planned tar is missing on Drive.
    drive_files = {str(f["name"]): f for f in client.list_files(tar_folder_id, suffix=".tar")}
    for sl in slices:
        base = Path(sl["tar_path"]).name
        if base not in drive_files and sl["tar_path"] not in drive_files:
            raise RuntimeError(f"FAIL-CLOSED: planned tar {sl['tar_path']!r} not found in Drive folder {tar_folder_id}")

    bytes_downloaded = 0
    tars_done = 0
    tars_skipped = 0
    uploads: list[dict[str, Any]] = []

    def _upload_compact(tag: str) -> None:
        candidates = [
            store_dir / "extract_731_summary.json",
            store_dir / "aut_teachers" / "aut_summary.json",
            Path(glue_state_path),
            store_dir / "v3_aspects" / "store_meta.json",
            store_dir / "v3_windows" / "window_store_meta.json",
        ]
        for p in candidates:
            if p.is_file():
                meta = client.upload_file_verified(
                    p, out_folder_id, remote_name=f"{remote_prefix}/{tag}/{p.name}", mime_type="application/json"
                )
                uploads.append({"path": str(p), "id": meta.get("id"), "verified": bool(meta.get("verified"))})

    for sl in slices:
        tar_ref = str(sl["tar_path"])
        base = Path(tar_ref).name
        if tar_ref in completed or base in completed:
            tars_skipped += 1
            continue
        drive_meta = drive_files.get(base) or drive_files.get(tar_ref)
        if drive_meta is None:
            raise RuntimeError(f"FAIL-CLOSED: no Drive file for tar {tar_ref!r}")
        file_id = str(drive_meta["id"])

        # peak ceiling guard BEFORE downloading the next tar
        current = _tree_bytes(work_dir) + _tree_bytes(store_dir)
        expected = int(drive_meta.get("size") or 0)
        if current + expected > peak_ceiling_bytes:
            raise RuntimeError(
                f"FAIL-CLOSED peak ceiling: current={current} + tar={expected} > {peak_ceiling_bytes} bytes"
            )

        tmp_tar = tmp_tar_dir / base
        dl = client.download_to_file(
            file_id,
            tmp_tar,
            expected_size=int(drive_meta["size"]) if drive_meta.get("size") else None,
            expected_md5=str(drive_meta.get("md5Checksum") or "") or None,
        )
        bytes_downloaded += int(dl["size"])

        slice_manifest = write_slice_manifest(
            sl,
            report=report,
            local_tar_path=tmp_tar,
            out_path=slice_dir / f"{base}.slice.json",
        )
        asp_summary = aspect_runner(slice_manifest, int(sl["slot_offset"]), total_slots)
        aut_summary = aut_runner(slice_manifest, int(sl["slot_offset"]), total_slots) if aut_runner else None

        # delete the tar immediately after successful extraction (section 4.3)
        tmp_tar.unlink(missing_ok=True)
        for stale in tmp_tar_dir.glob(base + ".part*"):
            stale.unlink(missing_ok=True)

        completed.add(tar_ref)
        completed.add(base)
        state["completed_tars"] = sorted(completed)
        save_glue_state(Path(glue_state_path), state)
        tars_done += 1

        tag = f"tar{tars_done:04d}"
        _upload_compact(tag)
        if backup_every > 0 and tars_done % backup_every == 0:
            _upload_compact(f"backup{tars_done:04d}")

        print(
            f"[g4_stream] tar done={tars_done}/{len(slices)} slot_offset={sl['slot_offset']} "
            f"n_slots={sl['n_slots']} asp={asp_summary.get('status')} "
            f"aut={aut_summary.get('status') if aut_summary else 'skipped'} "
            f"dl_mb={bytes_downloaded / 1e6:.1f} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    summary = {
        "status": "completed",
        "tars_done": tars_done,
        "tars_total": len(slices),
        "tars_skipped_resume": tars_skipped,
        "total_slots": total_slots,
        "g1_dropped_tracks": len(dropped),
        "g1_kept_tracks": len(kept),
        "bytes_downloaded": bytes_downloaded,
        "download_mb_s": round(bytes_downloaded / 1e6 / max(1e-3, time.monotonic() - t0), 3),
        "uploads": len(uploads),
        "all_uploads_verified": all(u["verified"] for u in uploads),
        "peak_ceiling_bytes": int(peak_ceiling_bytes),
        "final_tree_bytes": _tree_bytes(work_dir) + _tree_bytes(store_dir),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (work_dir / "g4_stream_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Catalog-indexed phase-1 store assembler (section 4.4)
# ---------------------------------------------------------------------------


def assemble_catalog_indexed_store(
    out_root: Path,
    catalog_manifest_path: Path,
    *,
    block_rows: int = 4096,
) -> dict[str, Any]:
    """Reorder slot-indexed v3_aspects memmaps into catalog row order (apples-to-apples with #622b).

    Joins `v3_windows/item_to_slot.npy` (catalog row -> global slot) with the slot-indexed
    aspects/arc/dynamics memmaps and writes `v3_aspects/catalog/` copies in catalog row order.
    Unmapped catalog rows stay zero. Updates store_meta.json with index_mode
    "legacy_catalog_mega" and the canonical v3_init_sha256 carried from the existing meta.
    Memory-bounded: copies in row blocks, never materializes the full store in RAM.
    """
    out_root = Path(out_root)
    asp_dir = out_root / "v3_aspects"
    win_dir = out_root / "v3_windows"
    its_path = win_dir / "item_to_slot.npy"
    if not its_path.is_file():
        raise RuntimeError(f"FAIL-CLOSED: {its_path} missing (run extractor with --catalog-manifest)")
    item_to_slot = np.load(its_path).astype(np.int64)
    cat_doc = json.loads(Path(catalog_manifest_path).read_text(encoding="utf-8"))
    n_catalog = len(cat_doc.get("track_ids") or [])
    if item_to_slot.shape[0] != n_catalog:
        raise RuntimeError(
            f"FAIL-CLOSED: item_to_slot rows {item_to_slot.shape[0]} != catalog rows {n_catalog}"
        )

    meta_p = asp_dir / "store_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    v3_init_sha256 = str(meta.get("v3_init_sha256") or "")
    if not v3_init_sha256:
        raise RuntimeError("FAIL-CLOSED: aspect store_meta.json missing canonical v3_init_sha256")

    cat_dir = asp_dir / "catalog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("aspects.npy", "aspects.npy"),
        ("arc_tokens.npy", "arc_tokens.npy"),
        ("dynamics_16.npy", "dynamics_16.npy"),
    ]
    n_mapped = int((item_to_slot >= 0).sum())
    for src_name, dst_name in specs:
        src_p = asp_dir / src_name
        if not src_p.is_file():
            raise RuntimeError(f"FAIL-CLOSED: {src_p} missing")
        src = np.load(src_p, mmap_mode="r")
        if src.shape[0] <= int(item_to_slot.max(initial=-1)):
            raise RuntimeError(
                f"FAIL-CLOSED: {src_name} has {src.shape[0]} rows but item_to_slot references slot "
                f"{int(item_to_slot.max())}"
            )
        dst = np.lib.format.open_memmap(cat_dir / dst_name, mode="w+", dtype=src.dtype, shape=(n_catalog,) + src.shape[1:])
        dst[:] = 0
        for s0 in range(0, n_catalog, block_rows):
            s1 = min(n_catalog, s0 + block_rows)
            slots = item_to_slot[s0:s1]
            valid = slots >= 0
            if valid.any():
                dst[s0:s1][valid] = src[slots[valid]]
        dst.flush()
        del dst, src

    meta.update(
        {
            "index_mode": "legacy_catalog_mega",
            "catalog_indexed": True,
            "catalog_index_dir": "v3_aspects/catalog",
            "n_catalog": int(n_catalog),
            "n_catalog_mapped": n_mapped,
            "v3_init_sha256": v3_init_sha256,
        }
    )
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "status": "completed",
        "n_catalog": int(n_catalog),
        "n_catalog_mapped": n_mapped,
        "index_mode": "legacy_catalog_mega",
        "v3_init_sha256": v3_init_sha256,
        "catalog_dir": str(cat_dir),
    }


# ---------------------------------------------------------------------------
# CLI (real Colab path; Drive API v3 only)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="G4 streaming Drive API v3 shard glue (#1020 4.3/4.4, #1026 G1)")
    p.add_argument("--drive-token-file", type=str, required=True)
    p.add_argument("--tar-folder-id", type=str, required=True)
    p.add_argument("--out-folder-id", type=str, required=True)
    p.add_argument("--work-dir", type=str, required=True)
    p.add_argument("--store-dir", type=str, required=True)
    p.add_argument("--lake-manifest", type=str, required=True)
    p.add_argument("--catalog-manifest", type=str, default="")
    p.add_argument("--glue-state", type=str, required=True)
    p.add_argument("--audited-stems-file", type=str, default="")
    p.add_argument("--backup-every", type=int, default=8)
    p.add_argument("--peak-ceiling-gib", type=float, default=130.0)
    p.add_argument("--skip-aut", action="store_true")
    p.add_argument("--assemble-catalog", action="store_true", help="Run the catalog-indexed assembler after the loop")
    p.add_argument("--aspect-extra-args", type=str, default="[]", help="JSON list of extra extractor args")
    p.add_argument("--aut-extra-args", type=str, default="[]", help="JSON list of extra AuT extractor args")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from harvest_wave0_previews_colab import DriveV3Client, _load_drive_access_token

    _tok, token_refresh = _load_drive_access_token(token_file=Path(args.drive_token_file), sa_file=None)
    client = DriveV3Client(token_refresh)
    audited = None
    if args.audited_stems_file:
        audited = [str(x) for x in json.loads(Path(args.audited_stems_file).read_text(encoding="utf-8"))]
    catalog_manifest = Path(args.catalog_manifest) if args.catalog_manifest else None
    store_dir = Path(args.store_dir)
    aspect_runner = make_subprocess_aspect_runner(
        store_dir=store_dir,
        resume_npz=Path(args.work_dir) / "aspect_resume.npz",
        catalog_manifest=catalog_manifest,
        extra_args=json.loads(args.aspect_extra_args),
    )
    aut_runner = None
    if not args.skip_aut:
        aut_runner = make_subprocess_aut_runner(
            store_dir=store_dir,
            resume_npz=Path(args.work_dir) / "aut_resume.npz",
            extra_args=json.loads(args.aut_extra_args),
        )
    summary = run_streaming_shard_loop(
        client=client,
        tar_folder_id=args.tar_folder_id,
        out_folder_id=args.out_folder_id,
        work_dir=Path(args.work_dir),
        store_dir=store_dir,
        lake_manifest_path=Path(args.lake_manifest),
        glue_state_path=Path(args.glue_state),
        aspect_runner=aspect_runner,
        aut_runner=aut_runner,
        catalog_manifest_path=catalog_manifest,
        audited_stems=audited,
        backup_every=int(args.backup_every),
        peak_ceiling_bytes=int(args.peak_ceiling_gib * 1024**3),
    )
    if args.assemble_catalog:
        if catalog_manifest is None:
            raise SystemExit("FAIL-CLOSED: --assemble-catalog requires --catalog-manifest")
        summary["catalog_assembly"] = assemble_catalog_indexed_store(store_dir, catalog_manifest)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
