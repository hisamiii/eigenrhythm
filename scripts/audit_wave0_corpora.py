#!/usr/bin/env python3
"""Read-only Wave-0 open corpus manifest audit & `ZeroLeakageBlocklist` integration helper.

Documents and verifies the exact fail-closed scrubbing contract for the four Wave-0 open corpora:
  - `mlhd_plus`     : MetaBrainz/DDMAL MLHD+ (CC0 1.0)
  - `lb_feedback`   : ListenBrainz feedback (`score=-1` hate / `+1` love) + playlists (CC0 1.0)
  - `mtg_jamendo`   : MTG-Jamendo full-length audio + tags (CC per track)
  - `fma_full`      : FMA full-length audio (CC / CC0 per track, MIT/CC BY 4.0 meta)

Strictly read-only: reuses `eigenrhythm.taste_xfmr.data_packer.ZeroLeakageBlocklist` as the single
source of truth (zero duplicated normalizers), never mutates existing files, and never reads
`final_test`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eigenrhythm.taste_xfmr.data_packer import ZeroLeakageBlocklist


@dataclass(frozen=True)
class Wave0CorpusSpec:
    name: str
    license_class: str
    modality: str
    role: str
    user_blocklist_fields: tuple[str, ...]
    track_blocklist_fields: tuple[str, ...]
    local_manifest_candidates: tuple[str, ...]
    extra_rules: tuple[str, ...]


WAVE0_CORPUS_SPECS: tuple[Wave0CorpusSpec, ...] = (
    Wave0CorpusSpec(
        name="mlhd_plus",
        license_class="CC0-1.0",
        modality="timestamped_listens",
        role="taste_graph_expansion_and_sequences",
        user_blocklist_fields=("username",),
        track_blocklist_fields=("rec_mbid", "art_mbid", "artist", "title"),
        local_manifest_candidates=("wave3_dataprep/wave3_taste_summary.json",),
        extra_rules=(
            "scrub all bench_p6, ug1k, and sealed final_test usernames + MBIDs + artist/title keys",
            "tag era shift (2005-2013 vs 2024-2026) via rel_age_days / recency conditioning",
            "never feed future total repeat counts into causal history features",
        ),
    ),
    Wave0CorpusSpec(
        name="lb_feedback_playlists",
        license_class="CC0-1.0",
        modality="explicit_feedback_and_thematic_playlists",
        role="hard_negative_skip_veto_and_cross_artist_sets",
        user_blocklist_fields=("username",),
        track_blocklist_fields=("rec_mbid", "art_mbid", "artist", "title"),
        local_manifest_candidates=(
            "wave3_dataprep/wave3_taste_summary.json",
            "wave4_expansion/harvest_state.sqlite",
        ),
        extra_rules=(
            "route score=-1 (hate) directly into SkipVetoHead target supervision (tier -2)",
            "route score=+1 (love) into high-confidence positive supervision (tier +2)",
            "scrub playlist creator usernames and any playlist containing blocked eval artists/tracks",
        ),
    ),
    Wave0CorpusSpec(
        name="mtg_jamendo",
        license_class="CC_per_track",
        modality="full_length_audio_320kbps_mp3",
        role="hierarchical_multi_window_audio_pretraining",
        user_blocklist_fields=(),
        track_blocklist_fields=("track_id", "artist", "title"),
        local_manifest_candidates=("wave3_dataprep/wave3_audio_manifest.jsonl",),
        extra_rules=(
            "verify zero overlap on norm_artist, collapsed artist, and artist|||title before packing",
            "use uploader tags strictly as offline training supervision (never at test time)",
            "require <=1% corrupt/silence rate before promoting full-length shards",
        ),
    ),
    Wave0CorpusSpec(
        name="fma_full",
        license_class="CC_CC0_per_track_MIT_meta",
        modality="full_length_audio",
        role="hierarchical_multi_window_audio_to_taste",
        user_blocklist_fields=(),
        track_blocklist_fields=("track_id", "stem", "artist", "title"),
        local_manifest_candidates=("wave3_dataprep/wave3_audio_manifest.jsonl",),
        extra_rules=(
            "prioritize full-length re-fetch for FMA tracks covered by LB/MLHD+ listens",
            "verify zero overlap with bench_p6, ug1k, and sealed final_test artist/title keys",
            "enforce 50% random 30s-crop preview-parity masking during multi-window training",
        ),
    ),
)


def check_record_against_blocklist(
    corpus_name: str,
    record: dict[str, Any],
    blocklist: ZeroLeakageBlocklist,
) -> tuple[bool, str]:
    """Fail-closed per-record check using the shared `ZeroLeakageBlocklist`."""
    spec_map = {s.name: s for s in WAVE0_CORPUS_SPECS}
    if corpus_name not in spec_map:
        raise ValueError(f"Unknown Wave-0 corpus {corpus_name!r}; expected {sorted(spec_map)}")

    # Audit #6 P0-9: check username, user_key, creator, owner, orig_user_id, and mpd_pid/mpd_slice
    for u_field in ("username", "user_key", "creator", "owner"):
        u = record.get(u_field)
        if u is not None and str(u).strip():
            blocked, reason = blocklist.is_user_blocked(str(u))
            if blocked:
                return True, f"{corpus_name}:{reason}"
    if record.get("orig_user_id") is not None:
        blocked, reason = blocklist.is_user_blocked(orig_user_id=int(record["orig_user_id"]))
        if blocked:
            return True, f"{corpus_name}:{reason}"
    if record.get("mpd_pid") is not None or record.get("mpd_slice") is not None:
        blocked, reason = blocklist.is_user_blocked(
            mpd_pid=record.get("mpd_pid"),
            mpd_slice=record.get("mpd_slice"),
        )
        if blocked:
            return True, f"{corpus_name}:{reason}"

    def _check_one_track(rec: dict[str, Any]) -> tuple[bool, str]:
        return blocklist.is_track_blocked(
            artist=rec.get("artist_raw") or rec.get("artist") or rec.get("norm_artist"),
            title=rec.get("title_raw") or rec.get("title") or rec.get("norm_title"),
            rec_mbid=rec.get("rec_mbid") or rec.get("recording_mbid"),
            art_mbid=rec.get("art_mbid") or rec.get("artist_mbid"),
            track_id=rec.get("track_id"),
            stem=rec.get("stem"),
            deezer_track_id=rec.get("deezer_track_id"),
            itunes_track_id=rec.get("itunes_track_id"),
        )

    blocked, reason = _check_one_track(record)
    if blocked:
        return True, f"{corpus_name}:{reason}"

    # Also check nested `tracks` inside playlist records
    nested_tracks = record.get("tracks")
    if isinstance(nested_tracks, list):
        for tr in nested_tracks:
            if isinstance(tr, dict):
                b_tr, r_tr = _check_one_track(tr)
                if b_tr:
                    return True, f"{corpus_name}:playlist_track:{r_tr}"
    return False, ""


def audit_wave0_corpora(
    data_dir: str | Path,
    *,
    load_blocklist: bool = True,
) -> dict[str, Any]:
    """Build a strictly read-only manifest audit report for all Wave-0 open corpora."""
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data_dir does not exist: {root}")

    fingerprint: dict[str, Any] | None = None
    if load_blocklist:
        bl = ZeroLeakageBlocklist.from_data_dir(
            root,
            block_p6_held_r6_tracks=True,
            block_ug1k_eval_tracks=True,
            block_ug1k_metadata=True,
            block_mtt_eval_tracks=True,
            block_personal_library_tracks=True,
        )
        fingerprint = bl.audit_fingerprint()

    corpora_report: list[dict[str, Any]] = []
    for spec in WAVE0_CORPUS_SPECS:
        local_hits = []
        for rel in spec.local_manifest_candidates:
            p = root / rel
            local_hits.append({
                "rel_path": rel,
                "exists": p.is_file(),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.is_file() else 0.0,
            })
        corpora_report.append({
            "name": spec.name,
            "license_class": spec.license_class,
            "modality": spec.modality,
            "role": spec.role,
            "user_blocklist_fields": list(spec.user_blocklist_fields),
            "track_blocklist_fields": list(spec.track_blocklist_fields),
            "extra_rules": list(spec.extra_rules),
            "local_manifests": local_hits,
        })

    return {
        "schema_version": "wave0_corpora_audit_v1",
        "data_dir": str(root),
        "read_only": True,
        "final_test_touched": False,
        "blocklist_helper": "eigenrhythm.taste_xfmr.data_packer.ZeroLeakageBlocklist",
        "blocklist_fingerprint": fingerprint,
        "corpora": corpora_report,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only Wave-0 open corpus manifest audit.")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/q/Development/Projects/music-discovery/data"),
    )
    p.add_argument("--no-load-blocklist", action="store_true")
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = audit_wave0_corpora(args.data_dir, load_blocklist=not args.no_load_blocklist)
    text = json.dumps(report, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
