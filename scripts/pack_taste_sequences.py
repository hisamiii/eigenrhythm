#!/usr/bin/env python3
"""Zero-Leakage Multi-Source User Sequence Packer CLI (`#581` Phase 1).

Strictly CPU-only, read-only on all input databases (`mode=ro`), never mutates `data/library.db`,
`corpus.sqlite`, or `data/bench_p6/results_*.json`. Writes packed memmap `.npy` shards +
`manifest.json` (with full zero-leakage audit & SHA-256 blocklist fingerprints) under
`--output-dir` (default `data/phase9_taste_shards`).

Examples:
  # Read-only inventory of all local user-interaction datasets and blocklists:
  PYTHONPATH=src nice -n 19 .venv/bin/python scripts/pack_taste_sequences.py --inventory-only

  # Pack local Wave 3 surgical p6 sequences (strictly excluding p6 held_r6 unseen-artist tracks):
  PYTHONPATH=src nice -n 19 .venv/bin/python scripts/pack_taste_sequences.py \
    --catalog p6 --output-dir data/phase9_taste_shards_p6 --split-mode next_item
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterator
from pathlib import Path

from eigenrhythm.model.phase8_wave2 import resolve_data_dir
from eigenrhythm.taste_xfmr.data_packer import (
    CatalogManifestIndex,
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_remapped_surgical_csr,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    pack_user_sequences,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-leakage 290k-1M+ user sequence packer for Phase 9 Taste Xfmr.")
    p.add_argument("--data-dir", type=str, default=None, help="Root data directory (auto-resolved via git common dir).")
    p.add_argument("--output-dir", type=str, default="data/phase9_taste_shards", help="Output shard directory.")
    p.add_argument(
        "--catalog",
        choices=("p6", "ug1k", "both", "custom"),
        default="p6",
        help="Catalog source(s) to pack ('custom' matches external streams against --catalog-manifest / --catalog-meta-jsonl).",
    )
    p.add_argument("--catalog-name", type=str, default="wave34_100k", help="Catalog namespace when using --catalog custom or --catalog-manifest.")
    p.add_argument(
        "--catalog-manifest",
        type=str,
        default=None,
        help="Optional embedding table manifest.json (or keys JSON/NPZ/JSONL) defining exact 0..N-1 row order for 100k+ catalog packing.",
    )
    p.add_argument(
        "--catalog-meta-jsonl",
        action="append",
        default=[],
        help="Repeatable JSONL/JSON metadata manifest(s) (e.g. wave3_audio_manifest.jsonl, wave3_vocal_boost_manifest.jsonl, wave4_manifest.jsonl).",
    )
    p.add_argument(
        "--clean-mask-json",
        type=str,
        default=None,
        help="Optional wave3_audio_clean_mask.json to filter wave3_audio_manifest.jsonl rows when building CatalogManifestIndex.",
    )
    p.add_argument(
        "--include-remapped-p6-csr",
        action="store_true",
        default=False,
        help="When --catalog custom, also attempt read-only metadata remap from local p6 surgical CSR onto the custom catalog.",
    )
    p.add_argument("--inventory-only", action="store_true", help="Print read-only local dataset inventory and exit.")
    p.add_argument("--split-mode", choices=("next_item", "next_session"), default="next_item")
    p.add_argument("--shard-size-users", type=int, default=50_000)
    p.add_argument("--min-history-len", type=int, default=3)
    p.add_argument("--max-history-len", type=int, default=256)
    p.add_argument("--n-targets", type=int, default=1)
    p.add_argument("--synthetic-skip-rate", type=float, default=0.0)
    p.add_argument("--max-users", type=int, default=None, help="Optional user cap per source (useful for smoke tests).")
    p.add_argument("--block-p6-held-r6", dest="block_p6_held_r6", action="store_true", default=True)
    p.add_argument("--no-block-p6-held-r6", dest="block_p6_held_r6", action="store_false")
    p.add_argument("--block-ug1k-eval-tracks", action="store_true", default=False)
    p.add_argument("--block-personal-library-tracks", action="store_true", default=False)
    p.add_argument("--block-mtt-eval-tracks", dest="block_mtt_eval_tracks", action="store_true", default=True)
    p.add_argument("--no-block-mtt-eval-tracks", dest="block_mtt_eval_tracks", action="store_false")
    p.add_argument(
        "--catalog-emb-npz",
        type=str,
        default=None,
        help="Optional v2/v2.2 catalog embeddings npz (`keys` like 'track:<id>') to enforce metadata blocklist for p6 (or ug1k when --catalog ug1k).",
    )
    p.add_argument(
        "--ug1k-catalog-emb-npz",
        type=str,
        default=None,
        help="Optional v2/v2.2 ug1k catalog embeddings npz (`keys` like 'track:<id>') to enforce metadata blocklist on ug1k (used with --catalog ug1k or --catalog both).",
    )
    p.add_argument("--seed", type=int, default=2026)
    # Optional 1M+ external streaming hooks
    p.add_argument("--lfm2b-tsv", type=str, default=None, help="Optional path to LFM-2b listening events TSV(.gz/.bz2).")
    p.add_argument("--mpd-slice-dir", type=str, default=None, help="Optional path to Spotify MPD mpd.slice.*.json dir.")
    p.add_argument("--lb-jsonl", type=str, default=None, help="Optional path to ListenBrainz listens .jsonl(.gz).")
    p.add_argument("--track-lookup-json", type=str, default=None, help="Optional JSON mapping external track IDs/URIs/MBIDs -> int idx.")
    return p.parse_args(argv)


def _apply_catalog_emb_metadata_blocklist(
    *,
    catalog_name: str,
    emb_npz_path: str | Path,
    corpus_sqlite: Path,
    blocklist: ZeroLeakageBlocklist,
    track_artist_ids: object | None,
    meta_blocklist: ZeroLeakageBlocklist | None = None,
) -> int:
    """Enforce full metadata zero-leakage blocklist on `catalog_name` track indices via read-only `corpus.sqlite`."""
    import sqlite3 as _sqlite3

    import numpy as _np

    with _np.load(emb_npz_path, allow_pickle=False) as _ez:
        emb_keys = [str(k) for k in _ez["keys"].tolist()]
    con = _sqlite3.connect(f"file:{corpus_sqlite}?mode=ro", uri=True)
    try:
        meta_map: dict[str, tuple[str, str, str, str]] = {}
        for tid, art, title, rmbid, ambid in con.execute(
            "SELECT track_id, artist, title, recording_mbid, artist_mbid FROM catalog_tracks"
        ):
            rec = (art or "", title or "", rmbid or "", ambid or "")
            meta_map[f"track:{tid}"] = rec
            meta_map[str(tid)] = rec
    finally:
        con.close()

    check_bl = meta_blocklist if meta_blocklist is not None else blocklist
    aid_arr = _np.asarray(track_artist_ids, dtype=_np.int64) if track_artist_ids is not None else None
    cat_blocked = blocklist.blocked_track_indices.setdefault(catalog_name, set())
    n_added = 0
    for idx, key in enumerate(emb_keys):
        art, title, rmbid, ambid = meta_map.get(key, ("", "", "", ""))
        aid = int(aid_arr[idx]) if aid_arr is not None and idx < len(aid_arr) else None
        is_blk, _ = check_bl.is_track_blocked(
            catalog=catalog_name,
            track_idx=idx,
            artist_id=aid,
            artist=art,
            title=title,
            rec_mbid=rmbid,
            art_mbid=ambid,
        )
        if is_blk and int(idx) not in cat_blocked:
            cat_blocked.add(int(idx))
            n_added += 1
    return n_added


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else resolve_data_dir()

    inv = inventory_local_user_datasets(data_dir)
    if args.inventory_only:
        bl = ZeroLeakageBlocklist.from_data_dir(
            data_dir,
            block_p6_held_r6_tracks=bool(args.block_p6_held_r6),
            block_ug1k_eval_tracks=bool(args.block_ug1k_eval_tracks),
        )
        print(json.dumps({"inventory": inv, "blocklist_fingerprint": bl.audit_fingerprint()}, indent=2))
        return 0

    use_custom_catalog = (
        args.catalog == "custom"
        or bool(args.catalog_manifest)
        or bool(args.catalog_meta_jsonl)
    )
    if use_custom_catalog:
        # Fail-closed invariant for 100k+ Wave-3+4 catalog packing: strictly enforce BOTH
        # bench_p6 held_r6 unseen artists AND ug1k eval tracks/artists zero-leakage blocklists.
        if not bool(args.block_p6_held_r6):
            raise ValueError("Refusing 100k+ custom catalog packing with --no-block-p6-held-r6 (zero-leakage invariant)")
        block_ug1k_eval = True
        block_ug1k_meta_global = True
    else:
        block_ug1k_eval = bool(args.block_ug1k_eval_tracks)
        block_ug1k_meta_global = bool(args.block_ug1k_eval_tracks) or (args.catalog != "ug1k")

    blocklist = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        block_p6_held_r6_tracks=bool(args.block_p6_held_r6),
        block_ug1k_eval_tracks=block_ug1k_eval,
        block_ug1k_metadata=block_ug1k_meta_global,
        block_personal_library_tracks=bool(args.block_personal_library_tracks),
        block_mtt_eval_tracks=bool(args.block_mtt_eval_tracks),
    )

    streams: list[Iterator[UserSequenceRecord]] = []
    catalog_track_artist_ids: dict[str, object] = {}
    catalog_manifest_audit: dict[str, object] | None = None
    catalog_index: CatalogManifestIndex | None = None
    n_catalog_items = 0

    if use_custom_catalog:
        meta_paths = list(args.catalog_meta_jsonl or [])
        if not meta_paths and not args.catalog_manifest:
            raise ValueError("--catalog custom requires --catalog-manifest and/or --catalog-meta-jsonl")
        if args.catalog_manifest and not meta_paths:
            raise ValueError(
                "Refusing --catalog-manifest without --catalog-meta-jsonl: metadata manifest(s) are "
                "required for fail-closed zero-leakage blocklist verification"
            )
        catalog_index = CatalogManifestIndex.from_manifests(
            meta_paths,
            order_manifest=args.catalog_manifest,
            clean_mask_json=args.clean_mask_json,
            catalog_name=str(args.catalog_name),
        )
        catalog_manifest_audit = catalog_index.apply_zero_leakage_blocklist(
            blocklist,
            catalog_name=str(args.catalog_name),
            block_unverified_metadata=True,
        )
        catalog_track_artist_ids[str(args.catalog_name)] = catalog_index.artist_ids
        n_catalog_items = max(n_catalog_items, int(catalog_index.n_tracks))
        if bool(args.include_remapped_p6_csr):
            p6_npz = data_dir / "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
            p6_corpus = data_dir / "bench_p6/corpus.sqlite"
            if p6_npz.is_file() and p6_corpus.is_file():
                emb_keys: list[str] | None = None
                p6_keys_json = data_dir / "bench_p6/embeddings_v2/keys.json"
                if p6_keys_json.is_file():
                    emb_keys = [str(k) for k in json.loads(p6_keys_json.read_text(encoding="utf-8"))]
                streams.append(
                    iter_remapped_surgical_csr(
                        p6_npz,
                        p6_corpus,
                        catalog_index=catalog_index,
                        source_catalog="p6",
                        emb_keys=emb_keys,
                        max_users=args.max_users,
                        min_interactions=int(args.min_history_len) + int(args.n_targets),
                    )
                )
    if args.catalog in ("p6", "both"):
        p6_npz = data_dir / "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"
        if p6_npz.is_file():
            import numpy as _np

            with _np.load(p6_npz, allow_pickle=False) as _z:
                if "track_artist_id" in _z:
                    p6_aids = _z["track_artist_id"].copy()
                    catalog_track_artist_ids["p6"] = p6_aids
                    n_catalog_items = max(n_catalog_items, int(len(p6_aids)))

            # If catalog embedding npz + bench_p6/corpus.sqlite are present, enforce full metadata
            # zero-leakage blocklist (ug1k + personal + mtt + p6 held_r6) on p6 track indices.
            p6_corpus = data_dir / "bench_p6/corpus.sqlite"
            if args.catalog_emb_npz and p6_corpus.is_file():
                _apply_catalog_emb_metadata_blocklist(
                    catalog_name="p6",
                    emb_npz_path=args.catalog_emb_npz,
                    corpus_sqlite=p6_corpus,
                    blocklist=blocklist,
                    track_artist_ids=catalog_track_artist_ids.get("p6"),
                )

            streams.append(
                iter_wave3_surgical_csr(
                    p6_npz,
                    catalog="p6",
                    max_users=args.max_users,
                    min_interactions=int(args.min_history_len) + int(args.n_targets),
                )
            )
    if args.catalog in ("ug1k", "both"):
        ug_npz = data_dir / "wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz"
        if ug_npz.is_file():
            import numpy as _np

            with _np.load(ug_npz, allow_pickle=False) as _z:
                if "track_artist_id" in _z:
                    ug_aids = _z["track_artist_id"].copy()
                    catalog_track_artist_ids["ug1k"] = ug_aids
                    n_catalog_items = max(n_catalog_items, int(len(ug_aids)))

            # Apply metadata zero-leakage blocklist on ug1k track indices too (when emb npz + corpus.sqlite exist).
            # When packing ug1k with block_ug1k_eval_tracks=False, check against all OTHER eval blocklists
            # (p6 held_r6, mtt, personal_library) without self-blocking ug1k's own catalog metadata.
            ug_corpus = data_dir / "bench_underground_1k/corpus.sqlite"
            ug_emb_npz = args.ug1k_catalog_emb_npz or (args.catalog_emb_npz if args.catalog == "ug1k" else None)
            if ug_emb_npz and ug_corpus.is_file():
                ug_meta_bl = (
                    blocklist
                    if (bool(args.block_ug1k_eval_tracks) or not block_ug1k_meta_global)
                    else ZeroLeakageBlocklist.from_data_dir(
                        data_dir,
                        block_p6_held_r6_tracks=bool(args.block_p6_held_r6),
                        block_ug1k_eval_tracks=False,
                        block_ug1k_metadata=False,
                        block_personal_library_tracks=bool(args.block_personal_library_tracks),
                        block_mtt_eval_tracks=bool(args.block_mtt_eval_tracks),
                    )
                )
                _apply_catalog_emb_metadata_blocklist(
                    catalog_name="ug1k",
                    emb_npz_path=ug_emb_npz,
                    corpus_sqlite=ug_corpus,
                    blocklist=blocklist,
                    track_artist_ids=catalog_track_artist_ids.get("ug1k"),
                    meta_blocklist=ug_meta_bl,
                )

            streams.append(
                iter_wave3_surgical_csr(
                    ug_npz,
                    catalog="ug1k",
                    max_users=args.max_users,
                    min_interactions=int(args.min_history_len) + int(args.n_targets),
                )
            )

    lookup: dict[str, int] | None = None
    if args.track_lookup_json:
        lookup = {str(k): int(v) for k, v in json.loads(Path(args.track_lookup_json).read_text(encoding="utf-8")).items()}
    elif catalog_index is None:
        lookup = {}

    if args.lfm2b_tsv:
        streams.append(
            iter_lfm2b_tsv(
                args.lfm2b_tsv,
                track_lookup=lookup,
                catalog_index=catalog_index,
                max_users=args.max_users,
            )
        )
    if args.mpd_slice_dir:
        streams.append(
            iter_spotify_mpd_slices(
                args.mpd_slice_dir,
                track_lookup=lookup,
                catalog_index=catalog_index,
                max_playlists=args.max_users,
            )
        )
    if args.lb_jsonl:
        streams.append(
            iter_listenbrainz_jsonl(
                args.lb_jsonl,
                rec_mbid_lookup=lookup,
                catalog_index=catalog_index,
                max_users=args.max_users,
            )
        )

    pc = PackerConfig(
        seed=int(args.seed),
        shard_size_users=int(args.shard_size_users),
        min_history_len=int(args.min_history_len),
        max_history_len=int(args.max_history_len),
        n_targets=int(args.n_targets),
        split_mode=args.split_mode,
        synthetic_skip_rate=float(args.synthetic_skip_rate),
        n_catalog_items=int(n_catalog_items),
    )
    manifest = pack_user_sequences(
        itertools.chain.from_iterable(streams),
        args.output_dir,
        blocklist=blocklist,
        cfg=pc,
        catalog_track_artist_ids=catalog_track_artist_ids,
        catalog_manifest_audit=catalog_manifest_audit,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
