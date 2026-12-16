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
    PackerConfig,
    UserSequenceRecord,
    ZeroLeakageBlocklist,
    inventory_local_user_datasets,
    iter_lfm2b_tsv,
    iter_listenbrainz_jsonl,
    iter_spotify_mpd_slices,
    iter_wave3_surgical_csr,
    pack_user_sequences,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-leakage 290k-1M+ user sequence packer for Phase 9 Taste Xfmr.")
    p.add_argument("--data-dir", type=str, default=None, help="Root data directory (auto-resolved via git common dir).")
    p.add_argument("--output-dir", type=str, default="data/phase9_taste_shards", help="Output shard directory.")
    p.add_argument("--catalog", choices=("p6", "ug1k", "both"), default="p6", help="Local surgical CSR source(s) to pack.")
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
        help="Optional v2/v2.2 catalog embeddings npz (`keys` like 'track:<id>') to enforce metadata blocklist across bench_p6/ug1k/personal/mtt.",
    )
    p.add_argument("--seed", type=int, default=2026)
    # Optional 1M+ external streaming hooks
    p.add_argument("--lfm2b-tsv", type=str, default=None, help="Optional path to LFM-2b listening events TSV(.gz/.bz2).")
    p.add_argument("--mpd-slice-dir", type=str, default=None, help="Optional path to Spotify MPD mpd.slice.*.json dir.")
    p.add_argument("--lb-jsonl", type=str, default=None, help="Optional path to ListenBrainz listens .jsonl(.gz).")
    p.add_argument("--track-lookup-json", type=str, default=None, help="Optional JSON mapping external track IDs/URIs/MBIDs -> int idx.")
    return p.parse_args(argv)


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

    blocklist = ZeroLeakageBlocklist.from_data_dir(
        data_dir,
        block_p6_held_r6_tracks=bool(args.block_p6_held_r6),
        block_ug1k_eval_tracks=bool(args.block_ug1k_eval_tracks),
        block_personal_library_tracks=bool(args.block_personal_library_tracks),
        block_mtt_eval_tracks=bool(args.block_mtt_eval_tracks),
    )

    streams: list[Iterator[UserSequenceRecord]] = []
    catalog_track_artist_ids: dict[str, object] = {}
    n_catalog_items = 0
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
                import sqlite3 as _sqlite3

                with _np.load(args.catalog_emb_npz, allow_pickle=False) as _ez:
                    emb_keys = [str(k) for k in _ez["keys"].tolist()]
                con = _sqlite3.connect(f"file:{p6_corpus}?mode=ro", uri=True)
                try:
                    meta_map = {
                        f"track:{tid}": (art or "", title or "", rmbid or "", ambid or "")
                        for tid, art, title, rmbid, ambid in con.execute(
                            "SELECT track_id, artist, title, recording_mbid, artist_mbid FROM catalog_tracks"
                        )
                    }
                finally:
                    con.close()
                p6_aid_arr = catalog_track_artist_ids.get("p6")
                p6_blocked = blocklist.blocked_track_indices.setdefault("p6", set())
                for idx, key in enumerate(emb_keys):
                    art, title, rmbid, ambid = meta_map.get(key, ("", "", "", ""))
                    aid = int(p6_aid_arr[idx]) if p6_aid_arr is not None and idx < len(p6_aid_arr) else None
                    is_blk, _ = blocklist.is_track_blocked(
                        catalog="p6",
                        track_idx=idx,
                        artist_id=aid,
                        artist=art,
                        title=title,
                        rec_mbid=rmbid,
                        art_mbid=ambid,
                    )
                    if is_blk:
                        p6_blocked.add(int(idx))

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
            streams.append(
                iter_wave3_surgical_csr(
                    ug_npz,
                    catalog="ug1k",
                    max_users=args.max_users,
                    min_interactions=int(args.min_history_len) + int(args.n_targets),
                )
            )

    lookup: dict[str, int] = {}
    if args.track_lookup_json:
        lookup = {str(k): int(v) for k, v in json.loads(Path(args.track_lookup_json).read_text(encoding="utf-8")).items()}

    if args.lfm2b_tsv:
        streams.append(iter_lfm2b_tsv(args.lfm2b_tsv, track_lookup=lookup, max_users=args.max_users))
    if args.mpd_slice_dir:
        streams.append(iter_spotify_mpd_slices(args.mpd_slice_dir, track_lookup=lookup, max_playlists=args.max_users))
    if args.lb_jsonl:
        streams.append(iter_listenbrainz_jsonl(args.lb_jsonl, rec_mbid_lookup=lookup, max_users=args.max_users))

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
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
