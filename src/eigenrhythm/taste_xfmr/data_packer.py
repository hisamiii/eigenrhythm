"""Zero-Leakage `290k-1M+` Multi-Source User Sequence Packer for Phase 9 (`#581`).

Builds deterministic, memory-mapped (`.npy` CSR) user-sequence shards with:
  1. **Fail-closed zero-leakage enforcement** (`ZeroLeakageBlocklist`): blocks all eval users
     (`bench_p6` corpus + 1k eval, `ug1k` 1k eval, `sealed_mpd` playlists + disjoint MPD slices,
     personal `library.db` user) and eval tracks/artists (`p6` `held_r6` unseen artists/tracks,
     `ug1k` catalog tracks/artists when `strict_zero_cf_pure_audio=True`). All SQLite databases
     are opened strictly read-only (`mode=ro`).
  2. **Causal next-item & next-session temporal splitting**: enforces `max(hist_ts) <= min(tgt_ts)`
     on timestamped streams and strict user-disjoint deterministic `train / val / test` splits.
  3. **Real & synthetic skip-ratio support**: preserves real completion ratios / skip signals
     when present (ListenBrainz, LFM-2b) and supports explicitly tagged synthetic skip augmentation
     (`is_synthetic_skip=1`, disabled cleanly via `synthetic_skip_rate=0.0`) on count-only CSR sets.
  4. **Local `290k+` + Streaming `1M+` Hooks**: ingests local Wave 3 surgical matrices
     (`external_lb_wave3_p6_clean_surgical.npz`, `external_lb_wave3_ug1k_clean_surgical.npz`)
     today AND exposes clean streaming iterators for full `LFM-2b`, `Spotify MPD`, and
     `ListenBrainz` dumps up to `1M+` users without schema changes.
  5. **Full-track chronological `K=6` section contract**: `TasteXfmrConfig.causal_heard_section_mask=True`
     maps `completion_ratio` in `[0, 1]` to heard sections `k < ceil(clamp(completion_ratio, 0, 1) * K)`.
     This mapping is physically causal ONLY when catalog audio `K=6` sections span `[0%, 100%]` of
     each track chronologically (or the exact clip `completion_ratio` is measured against). Packs built
     for single-chunk middle previews must declare `section_span_mode="single_chunk_preview"` and
     disable `causal_heard_section_mask=False`.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.bench.academic_suite import DISJOINT_MPD_SLICES_100
from eigenrhythm.textnorm import (
    MUSICBRAINZ_SPA_MBIDS,
    collapse_artist_key_safe as _textnorm_collapse_artist_key_safe,
    extract_leakage_artist_tokens as _textnorm_extract_leakage_artist_tokens,
    fold as _textnorm_fold,
    fold_latin_extra as _textnorm_fold_latin_extra,
    norm_artist_nfkd as _textnorm_artist_nfkd,
    norm_title_nfkd as _textnorm_title_nfkd,
    split_artists as _textnorm_split_artists,
)


SOURCE_NAME_TO_ID: dict[str, int] = {
    "listenbrainz_2026_clean": 0,
    "spotify_mpd_100k": 1,
    "mlhd_plus_complete": 2,
    "lastfm_360k_zenodo": 3,
    "lfm_1b_zenodo": 4,
    "lfm_2b_stream": 5,
    "spotify_mpd_full_stream": 6,
    "listenbrainz_full_stream": 7,
}
ID_TO_SOURCE_NAME: dict[int, str] = {v: k for k, v in SOURCE_NAME_TO_ID.items()}

CATALOG_NAME_TO_ID: dict[str, int] = {
    "p6": 0,
    "ug1k": 1,
}
ID_TO_CATALOG_NAME: dict[int, str] = {v: k for k, v in CATALOG_NAME_TO_ID.items()}

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2

SECTION_SPAN_MODES: tuple[str, ...] = (
    "full_track_chronological",
    "single_chunk_preview",
)


def assert_chronological_section_contract(
    section_span_mode: str,
    *,
    temporal_k: int = 6,
    causal_heard_section_mask: bool = True,
) -> None:
    """Assert the full-track chronological `K`-section contract required by causal heard-section masking.

    Raises `ValueError` fail-closed if `section_span_mode` is unknown, `temporal_k < 1`, or
    `causal_heard_section_mask=True` is paired with non-chronological single-chunk preview sections.
    """
    if section_span_mode not in SECTION_SPAN_MODES:
        raise ValueError(
            f"section_span_mode must be one of {SECTION_SPAN_MODES}, got {section_span_mode!r}"
        )
    if int(temporal_k) < 1:
        raise ValueError(f"temporal_k must be >= 1, got {temporal_k}")
    if causal_heard_section_mask and section_span_mode != "full_track_chronological":
        raise ValueError(
            "causal_heard_section_mask=True requires section_span_mode='full_track_chronological' "
            f"(K={temporal_k} sections spanning [0%, 100%] of the track chronologically); "
            f"got section_span_mode={section_span_mode!r}. Set causal_heard_section_mask=False "
            "for non-chronological single-chunk preview embeddings."
        )


class ZeroLeakagePackError(RuntimeError):
    """Raised fail-closed whenever an eval user or eval track leaks into packed shards."""


def normalize_text(text: str | None) -> str:
    """Hardened NFKC/NFKD + Latin-extra folded + casefolded whitespace-normalized text (delegates to `textnorm`)."""
    if not text:
        return ""
    s = _textnorm_fold(_textnorm_fold_latin_extra(text))
    return " ".join(s.split())


def normalize_artist(text: str | None) -> str:
    """Canonical hardened artist normalization (single source of truth via `textnorm.norm_artist_nfkd`)."""
    if not text:
        return ""
    return _textnorm_artist_nfkd(text)


def normalize_title(text: str | None) -> str:
    """Canonical hardened title normalization (single source of truth via `textnorm.norm_title_nfkd`)."""
    if not text:
        return ""
    return _textnorm_title_nfkd(text)


def collapse_artist_text(norm_artist_str: str) -> str:
    """Space/punctuation-collapsed artist key (single source of truth via `textnorm.collapse_artist_key_safe`)."""
    return _textnorm_collapse_artist_key_safe(norm_artist_str)


def extract_artist_keys(
    artist: str | None,
    title: str | None = None,
    *,
    include_extra_splits: bool = True,
) -> tuple[set[str], set[str]]:
    """Extract `(norm_keys, collapsed_keys)` via `textnorm.extract_leakage_artist_tokens` + `collapse_artist_key_safe`."""
    del include_extra_splits  # single source of truth: always use full leakage extractor from textnorm
    norm_keys = _textnorm_extract_leakage_artist_tokens(artist, title, include_cjk_aliases=True)
    collapsed_keys = {
        col
        for tok in norm_keys
        if (col := _textnorm_collapse_artist_key_safe(tok))
    }
    return norm_keys, collapsed_keys


def _sha256_sorted_strings(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(set(items)):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only (`mode=ro`, immutable-safe, never writes)."""
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


# ---------------------------------------------------------------------------
# Local Dataset Inventory (Strictly Read-Only)
# ---------------------------------------------------------------------------


def inventory_local_user_datasets(data_dir: str | Path) -> dict[str, Any]:
    """Audit all user-interaction and eval datasets present under `data_dir` (strictly read-only)."""
    root = Path(data_dir)
    inv: dict[str, Any] = {
        "data_dir": str(root),
        "trainable_interaction_matrices": {},
        "eval_corpora_blocklist_only": {},
        "blocklist_files": {},
        "external_1m_raw_dumps_present": {
            "lfm_2b": False,
            "spotify_mpd_full": False,
            "listenbrainz_full": False,
        },
    }

    npz_specs = [
        ("wave3_p6_surgical", "wave3_hygiene/external_lb_wave3_p6_clean_surgical.npz"),
        ("wave3_ug1k_surgical", "wave3_hygiene/external_lb_wave3_ug1k_clean_surgical.npz"),
        ("wave3_p6_raw", "wave3_dataprep/external_lb_wave3_p6.npz"),
        ("wave3_ug1k_raw", "wave3_dataprep/external_lb_wave3_ug1k.npz"),
        ("bench_p6_lb_100k", "bench_p6/external_lb_100k.npz"),
    ]
    for key, rel in npz_specs:
        p = root / rel
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            entry: dict[str, Any] = {
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "n_track_users": int(len(z["t_ptr"]) - 1) if "t_ptr" in z else 0,
                "n_track_interactions": int(len(z["t_idx"])) if "t_idx" in z else 0,
                "n_artist_users": int(len(z["a_ptr"]) - 1) if "a_ptr" in z else 0,
                "n_artist_interactions": int(len(z["a_idx"])) if "a_idx" in z else 0,
                "n_catalog_tracks": int(len(z["track_artist_id"])) if "track_artist_id" in z else 0,
                "has_timestamps": False,
                "has_real_skips": False,
            }
            if "meta_json" in z:
                mj = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                entry["source_names"] = mj.get("source_names", [])
                entry["zero_overlap_verified"] = bool(mj.get("zero_overlap_verified", False))
            inv["trainable_interaction_matrices"][key] = entry

    # Eval corpora (strictly read-only & blocklist-only)
    for key, rel in (
        ("bench_p6_corpus", "bench_p6/corpus.sqlite"),
        ("bench_ug1k_corpus", "bench_underground_1k/corpus.sqlite"),
        ("personal_library", "library.db"),
    ):
        p = root / rel
        if not p.is_file():
            continue
        conn = _open_sqlite_ro(p)
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            counts = {}
            for t in tables:
                if t in ("users", "user_listens", "catalog_tracks", "tracks", "ytm_plays", "lastfm_scrobbles", "listening_sessions", "skip_events"):
                    counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0])
            inv["eval_corpora_blocklist_only"][key] = {
                "path": str(p),
                "role": "eval_blocklist_only",
                "counts": counts,
            }
        finally:
            conn.close()

    mpd_man = root / "academic_suite/spotify_mpd_sealed/sealed_mpd_manifest.json"
    if mpd_man.is_file():
        mm = json.loads(mpd_man.read_text(encoding="utf-8"))
        inv["eval_corpora_blocklist_only"]["spotify_mpd_sealed"] = {
            "path": str(mpd_man),
            "role": "eval_blocklist_only",
            "n_train_users": mm.get("n_train_users"),
            "n_val_users": mm.get("n_val_users"),
            "n_test_users": mm.get("n_test_users"),
            "n_slices_used": len(mm.get("slices_used", mm.get("disjoint_slices", []))),
        }

    for key, rel in (
        ("wave3_blocklist", "wave3_dataprep/wave3_blocklist.json"),
        ("wave3_vocal_boost_blocklist", "wave3_vocal_boost/wave3_vocal_boost_blocklist.json"),
        ("wave4_blocklist", "wave4_expansion/wave4_blocklist.json"),
    ):
        p = root / rel
        if p.is_file():
            inv["blocklist_files"][key] = {
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            }

    # Wave-3 + vocal_boost + Wave-4 catalog manifests & precomputed frontend caches (strictly read-only)
    w34_inv: dict[str, Any] = {}
    w3_sum_p = root / "wave3_dataprep/wave3_audio_summary.json"
    w3_man_p = root / "wave3_dataprep/wave3_audio_manifest.jsonl"
    w3_mask_p = root / "wave3_hygiene/wave3_audio_clean_mask.json"
    if w3_sum_p.is_file() or w3_man_p.is_file():
        w3_entry: dict[str, Any] = {
            "manifest_path": str(w3_man_p) if w3_man_p.is_file() else None,
        }
        if w3_sum_p.is_file():
            s = json.loads(w3_sum_p.read_text(encoding="utf-8"))
            w3_entry["n_raw_tracks"] = int(s.get("total_clean_tracks", 0))
        if w3_mask_p.is_file():
            m = json.loads(w3_mask_p.read_text(encoding="utf-8"))
            w3_entry["n_clean_tracks"] = int(m.get("n_kept", 0))
            w3_entry["clean_mask_path"] = str(w3_mask_p)
        w34_inv["wave3_audio"] = w3_entry

    vb_sum_p = root / "wave3_vocal_boost/wave3_vocal_boost_summary.json"
    vb_man_p = root / "wave3_vocal_boost/wave3_vocal_boost_manifest.jsonl"
    if vb_sum_p.is_file() or vb_man_p.is_file():
        vb_entry: dict[str, Any] = {
            "manifest_path": str(vb_man_p) if vb_man_p.is_file() else None,
        }
        if vb_sum_p.is_file():
            s = json.loads(vb_sum_p.read_text(encoding="utf-8"))
            vb_entry["n_clean_tracks"] = int(s.get("total_clean_tracks", 0))
            vb_entry["unique_norm_artists"] = int(s.get("unique_norm_artists", 0))
        w34_inv["wave3_vocal_boost"] = vb_entry

    w4_sum_p = root / "wave4_expansion/wave4_summary.json"
    w4_man_p = root / "wave4_expansion/wave4_manifest.jsonl"
    w4_fe_p = root / "wave4_expansion/feats_u8/frontend_meta.json"
    if w4_sum_p.is_file() or w4_man_p.is_file():
        w4_entry: dict[str, Any] = {
            "manifest_path": str(w4_man_p) if w4_man_p.is_file() else None,
        }
        if w4_sum_p.is_file():
            s = json.loads(w4_sum_p.read_text(encoding="utf-8"))
            w4_entry["n_clean_tracks"] = int(s.get("total_clean_tracks", 0))
            w4_entry["unique_norm_artists"] = int(s.get("unique_norm_artists", 0))
            w4_entry["counts_by_source"] = s.get("counts_by_source", {})
            w4_entry["zero_leakage_verified"] = bool(s.get("zero_leakage_verified", False))
        if w4_fe_p.is_file():
            fm = json.loads(w4_fe_p.read_text(encoding="utf-8"))
            w4_entry["frontend_u8_n_tracks"] = int(fm.get("n_written", fm.get("n_tracks", 0)))
            w4_entry["frontend_u8_dir"] = str(w4_fe_p.parent)
        w34_inv["wave4_expansion"] = w4_entry

    if w34_inv:
        total_local_clean = sum(
            int(v.get("n_clean_tracks", v.get("n_raw_tracks", 0)))
            for v in w34_inv.values()
            if isinstance(v, dict)
        )
        w34_inv["total_local_manifest_clean_tracks"] = total_local_clean
        inv["wave3_wave4_catalog_manifests"] = w34_inv

    # Check if raw 1M+ dumps exist in data_dir
    for p in root.iterdir() if root.is_dir() else []:
        low = p.name.lower()
        if "lfm-2b" in low or "lfm2b" in low:
            inv["external_1m_raw_dumps_present"]["lfm_2b"] = True
        if "mpd_full" in low or "spotify_mpd_1m" in low:
            inv["external_1m_raw_dumps_present"]["spotify_mpd_full"] = True
        if "listenbrainz_dump" in low or "lb_full" in low:
            inv["external_1m_raw_dumps_present"]["listenbrainz_full"] = True

    return inv


# ---------------------------------------------------------------------------
# Zero-Leakage Blocklist
# ---------------------------------------------------------------------------


def _expand_canonical_track_id_aliases(
    track_id: str | None = None,
    stem: str | None = None,
    *,
    deezer_track_id: int | str | None = None,
    itunes_track_id: int | str | None = None,
) -> set[str]:
    """Expand track ID / stem strings into canonical lowercase blocklist lookup aliases."""
    out: set[str] = set()
    for raw in (track_id, stem):
        if raw is None:
            continue
        s = str(raw).strip().lower()
        if not s:
            continue
        out.add(s)
        if s.startswith("deezer:"):
            num = s.split(":", 1)[1].strip()
            if num:
                out.add(f"dz_{num}")
        elif s.startswith("dz_"):
            num = s[3:].strip()
            if num:
                out.add(f"deezer:{num}")
        elif s.startswith("itunes:"):
            num = s.split(":", 1)[1].strip()
            if num:
                out.add(f"it_{num}")
        elif s.startswith("it_"):
            num = s[3:].strip()
            if num:
                out.add(f"itunes:{num}")
    if deezer_track_id is not None:
        dz = str(deezer_track_id).strip().lower()
        if dz and dz != "none":
            if dz.startswith("deezer:"):
                dz = dz.split(":", 1)[1].strip()
            elif dz.startswith("dz_"):
                dz = dz[3:].strip()
            if dz:
                out.add(f"deezer:{dz}")
                out.add(f"dz_{dz}")
    if itunes_track_id is not None:
        it = str(itunes_track_id).strip().lower()
        if it and it != "none":
            if it.startswith("itunes:"):
                it = it.split(":", 1)[1].strip()
            elif it.startswith("it_"):
                it = it[3:].strip()
            if it:
                out.add(f"itunes:{it}")
                out.add(f"it_{it}")
    return out


@dataclass
class ZeroLeakageBlocklist:
    """Strict eval-user and eval-track/artist blocklist for zero-leakage taste packing."""

    blocked_usernames: set[str] = field(default_factory=set)
    blocked_orig_user_ids: set[int] = field(default_factory=set)
    blocked_mpd_pids: set[int] = field(default_factory=set)
    blocked_mpd_slices: set[str] = field(default_factory=lambda: set(DISJOINT_MPD_SLICES_100))
    blocked_track_indices: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    blocked_track_ids: set[str] = field(default_factory=set)
    blocked_artist_ids: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    blocked_artists_norm: set[str] = field(default_factory=set)
    blocked_artists_collapsed: set[str] = field(default_factory=set)
    blocked_artist_titles_norm: set[str] = field(default_factory=set)
    blocked_artist_titles_collapsed: set[str] = field(default_factory=set)
    blocked_rec_mbids: set[str] = field(default_factory=set)
    blocked_art_mbids: set[str] = field(default_factory=set)
    blocked_deezer_artist_ids: set[str] = field(default_factory=set)
    blocked_itunes_artist_ids: set[str] = field(default_factory=set)
    loaded_sources: list[str] = field(default_factory=list)

    def add_blocked_user(
        self,
        *,
        username: str | None = None,
        orig_user_id: int | None = None,
        mpd_pid: int | None = None,
    ) -> None:
        if username:
            self.blocked_usernames.add(normalize_text(username))
        if orig_user_id is not None:
            self.blocked_orig_user_ids.add(int(orig_user_id))
        if mpd_pid is not None:
            self.blocked_mpd_pids.add(int(mpd_pid))

    def add_blocked_track(
        self,
        *,
        catalog: str | None = None,
        track_idx: int | None = None,
        artist_id: int | None = None,
        artist: str | None = None,
        title: str | None = None,
        rec_mbid: str | None = None,
        art_mbid: str | None = None,
        track_id: str | None = None,
        stem: str | None = None,
        deezer_track_id: int | str | None = None,
        itunes_track_id: int | str | None = None,
    ) -> None:
        if catalog is not None and track_idx is not None:
            self.blocked_track_indices[str(catalog)].add(int(track_idx))
        if catalog is not None and artist_id is not None:
            self.blocked_artist_ids[str(catalog)].add(int(artist_id))
        tid_aliases = _expand_canonical_track_id_aliases(
            track_id=track_id,
            stem=stem,
            deezer_track_id=deezer_track_id,
            itunes_track_id=itunes_track_id,
        )
        if tid_aliases:
            self.blocked_track_ids.update(tid_aliases)
        if artist:
            # Store canonical full & atomic split artist keys (never shatter protected bands in blocklist)
            norm_keys, col_keys = extract_artist_keys(artist, title=title, include_extra_splits=False)
            self.blocked_artists_norm.update(norm_keys)
            self.blocked_artists_collapsed.update(col_keys)
            if title:
                nt = normalize_title(title)
                if nt:
                    for nk in norm_keys:
                        self.blocked_artist_titles_norm.add(f"{nk}|||{nt}")
                    for ck in col_keys:
                        self.blocked_artist_titles_collapsed.add(f"{ck}|||{nt}")
        if rec_mbid:
            self.blocked_rec_mbids.add(str(rec_mbid).strip().lower())
        if art_mbid:
            amb_l = str(art_mbid).strip().lower()
            if amb_l and amb_l not in MUSICBRAINZ_SPA_MBIDS:
                self.blocked_art_mbids.add(amb_l)

    def add_blocked_artist_title_key(self, raw_at: str) -> None:
        """Ingest a pre-formatted `artist|||title` blocklist entry through hardened normalization."""
        if "|||" in raw_at:
            raw_a, raw_t = raw_at.split("|||", 1)
            na = normalize_artist(raw_a)
            nt = normalize_title(raw_t)
            if na and nt:
                self.blocked_artist_titles_norm.add(f"{na}|||{nt}")
                ca = collapse_artist_text(na)
                if ca:
                    self.blocked_artist_titles_collapsed.add(f"{ca}|||{nt}")
        else:
            s = normalize_text(raw_at)
            if s:
                self.blocked_artist_titles_norm.add(s)

    def is_user_blocked(
        self,
        user_key: str | None = None,
        *,
        orig_user_id: int | None = None,
        mpd_pid: int | None = None,
        mpd_slice: str | None = None,
    ) -> tuple[bool, str]:
        if user_key is not None and normalize_text(user_key) in self.blocked_usernames:
            return True, "blocked_username"
        if orig_user_id is not None and int(orig_user_id) in self.blocked_orig_user_ids:
            return True, "blocked_orig_user_id"
        if mpd_pid is not None and int(mpd_pid) in self.blocked_mpd_pids:
            return True, "blocked_mpd_pid"
        if mpd_slice is not None and str(mpd_slice) in self.blocked_mpd_slices:
            return True, "blocked_mpd_eval_slice"
        return False, ""

    def is_track_blocked(
        self,
        *,
        catalog: str | None = None,
        track_idx: int | None = None,
        artist_id: int | None = None,
        artist: str | None = None,
        title: str | None = None,
        rec_mbid: str | None = None,
        art_mbid: str | None = None,
        track_id: str | None = None,
        stem: str | None = None,
        deezer_track_id: int | str | None = None,
        itunes_track_id: int | str | None = None,
    ) -> tuple[bool, str]:
        if catalog is not None:
            cat = str(catalog)
            if track_idx is not None and int(track_idx) in self.blocked_track_indices.get(cat, set()):
                return True, f"blocked_track_idx:{cat}"
            if artist_id is not None and int(artist_id) in self.blocked_artist_ids.get(cat, set()):
                return True, f"blocked_artist_id:{cat}"
        if (track_id or stem or deezer_track_id is not None or itunes_track_id is not None) and self.blocked_track_ids:
            aliases = _expand_canonical_track_id_aliases(
                track_id=track_id,
                stem=stem,
                deezer_track_id=deezer_track_id,
                itunes_track_id=itunes_track_id,
            )
            if aliases & self.blocked_track_ids:
                return True, "blocked_track_id"
        if rec_mbid and str(rec_mbid).strip().lower() in self.blocked_rec_mbids:
            return True, "blocked_rec_mbid"
        if art_mbid:
            amb_l = str(art_mbid).strip().lower()
            if amb_l and amb_l not in MUSICBRAINZ_SPA_MBIDS and amb_l in self.blocked_art_mbids:
                return True, "blocked_art_mbid"
        if artist or title:
            norm_keys, col_keys = extract_artist_keys(artist, title=title, include_extra_splits=True)
            if norm_keys & self.blocked_artists_norm:
                return True, "blocked_artist_norm"
            if col_keys & self.blocked_artists_collapsed:
                return True, "blocked_artist_collapsed"
            if title:
                nt = normalize_title(title)
                if nt:
                    for nk in norm_keys:
                        if f"{nk}|||{nt}" in self.blocked_artist_titles_norm:
                            return True, "blocked_artist_title_norm"
                    for ck in col_keys:
                        if f"{ck}|||{nt}" in self.blocked_artist_titles_collapsed:
                            return True, "blocked_artist_title_collapsed"
        return False, ""

    def audit_fingerprint(self) -> dict[str, Any]:
        return {
            "counts": {
                "blocked_usernames": len(self.blocked_usernames),
                "blocked_orig_user_ids": len(self.blocked_orig_user_ids),
                "blocked_mpd_pids": len(self.blocked_mpd_pids),
                "blocked_mpd_slices": len(self.blocked_mpd_slices),
                "blocked_track_indices": {k: len(v) for k, v in sorted(self.blocked_track_indices.items())},
                "blocked_track_ids": len(self.blocked_track_ids),
                "blocked_artist_ids": {k: len(v) for k, v in sorted(self.blocked_artist_ids.items())},
                "blocked_artists_norm": len(self.blocked_artists_norm),
                "blocked_artists_collapsed": len(self.blocked_artists_collapsed),
                "blocked_artist_titles_norm": len(self.blocked_artist_titles_norm),
                "blocked_artist_titles_collapsed": len(self.blocked_artist_titles_collapsed),
                "blocked_rec_mbids": len(self.blocked_rec_mbids),
                "blocked_art_mbids": len(self.blocked_art_mbids),
            },
            "sha256": {
                "blocked_usernames": _sha256_sorted_strings(self.blocked_usernames),
                "blocked_orig_user_ids": _sha256_sorted_strings(str(i) for i in self.blocked_orig_user_ids),
                "blocked_mpd_pids": _sha256_sorted_strings(str(i) for i in self.blocked_mpd_pids),
                "blocked_track_ids": _sha256_sorted_strings(self.blocked_track_ids),
                "blocked_artists_norm": _sha256_sorted_strings(self.blocked_artists_norm),
                "blocked_artists_collapsed": _sha256_sorted_strings(self.blocked_artists_collapsed),
            },
            "loaded_sources": list(self.loaded_sources),
        }

    @classmethod
    def from_data_dir(
        cls,
        data_dir: str | Path,
        *,
        block_p6_held_r6_tracks: bool = True,
        block_ug1k_eval_tracks: bool = False,
        block_ug1k_metadata: bool = True,
        block_personal_library_tracks: bool = False,
        block_mtt_eval_tracks: bool = True,
    ) -> ZeroLeakageBlocklist:
        """Assemble full zero-leakage blocklist strictly read-only from local data directory."""
        root = Path(data_dir)
        bl = cls()

        include_ug1k_meta = bool(block_ug1k_metadata or block_ug1k_eval_tracks)

        # 1. Canonical Wave 3 blocklist JSON (hardened normalization + collapsed keys)
        w3_bl = root / "wave3_dataprep/wave3_blocklist.json"
        if w3_bl.is_file():
            d = json.loads(w3_bl.read_text(encoding="utf-8"))
            for key in ("p6_corpus_usernames", "ug1k_eval_1k_usernames", "lb_blocked_usernames"):
                for u in d.get(key, []):
                    bl.add_blocked_user(username=str(u))
            for uid in d.get("p6_eval_1k_orig_ids", []):
                bl.add_blocked_user(orig_user_id=int(uid))
            if include_ug1k_meta:
                for key in ("p6_held_r6_artists", "ug1k_catalog_artists", "audio_blocked_artists"):
                    for a in d.get(key, []):
                        bl.add_blocked_track(artist=str(a))
                for key in ("p6_held_r6_artist_titles", "ug1k_catalog_artist_titles", "audio_blocked_artist_titles"):
                    for at in d.get(key, []):
                        bl.add_blocked_artist_title_key(str(at))
                for m in d.get("audio_blocked_rec_mbids", []):
                    bl.blocked_rec_mbids.add(str(m).strip().lower())
                for m in d.get("audio_blocked_art_mbids", []):
                    bl.blocked_art_mbids.add(str(m).strip().lower())
            elif block_p6_held_r6_tracks:
                # Strictly foreign (non-ug1k) metadata only: skip union `audio_blocked_*` and `ug1k_catalog_*`
                # so packing `ug1k` never wipes `ug1k`'s own training catalog.
                for a in d.get("p6_held_r6_artists", []):
                    bl.add_blocked_track(artist=str(a))
                for at in d.get("p6_held_r6_artist_titles", []):
                    bl.add_blocked_artist_title_key(str(at))
            bl.loaded_sources.append(str(w3_bl))

        # 2. Bench P6 held_r6 unseen-artist track/artist indices (critical for 0%-CF pure-audio eval)
        fp6 = root / "bench_p6/fast_pack_p6f.npz"
        p6_held_r6_arr: np.ndarray | None = None
        if block_p6_held_r6_tracks and fp6.is_file():
            with np.load(fp6, allow_pickle=False) as z:
                if "held_r6_indices" in z:
                    r6 = z["held_r6_indices"].astype(np.int64)
                    p6_held_r6_arr = r6
                    bl.blocked_track_indices["p6"].update(int(i) for i in r6)
                    if "track_artist_id" in z:
                        arts = z["track_artist_id"].astype(np.int64)
                        bl.blocked_artist_ids["p6"].update(int(arts[i]) for i in r6 if 0 <= i < len(arts))
            bl.loaded_sources.append(str(fp6))

        # 3. Bench P6 & UG1K SQLite eval users & catalog metadata (strictly mode=ro)
        for rel, cat in (
            ("bench_p6/corpus.sqlite", "p6"),
            ("bench_underground_1k/corpus.sqlite", "ug1k"),
        ):
            dbp = root / rel
            if not dbp.is_file():
                continue
            conn = _open_sqlite_ro(dbp)
            try:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
                uname_col = "username" if "username" in cols else ("user_name" if "user_name" in cols else None)
                if uname_col:
                    for (uname,) in conn.execute(f"SELECT [{uname_col}] FROM users").fetchall():
                        if uname:
                            bl.add_blocked_user(username=str(uname))
                if cat == "p6" and block_p6_held_r6_tracks and p6_held_r6_arr is not None:
                    # Also populate p6 held_r6 artist/title/MBID metadata directly from bench_p6/corpus.sqlite
                    # so foreign p6 held_r6 tracks remain blocked even when union audio_blocked_* is skipped.
                    p6_keys_path = root / "bench_p6/embeddings_v2/keys.json"
                    if p6_keys_path.is_file():
                        p6_keys = json.loads(p6_keys_path.read_text(encoding="utf-8"))
                        r6_tids: set[int] = set()
                        for idx in p6_held_r6_arr.tolist():
                            if 0 <= int(idx) < len(p6_keys):
                                k = str(p6_keys[int(idx)])
                                if k.startswith("track:"):
                                    try:
                                        r6_tids.add(int(k.split(":", 1)[1]))
                                    except ValueError:
                                        pass
                        if r6_tids:
                            p6_ct_cols = {
                                r[1] for r in conn.execute("PRAGMA table_info(catalog_tracks)").fetchall()
                            }
                            if {"track_id", "artist", "title"}.issubset(p6_ct_cols):
                                has_rmb = "recording_mbid" in p6_ct_cols
                                has_amb = "artist_mbid" in p6_ct_cols
                                has_dz = "deezer_track_id" in p6_ct_cols
                                has_it = "itunes_track_id" in p6_ct_cols
                                sel = (
                                    "SELECT track_id, artist, title, "
                                    + ("recording_mbid" if has_rmb else "NULL")
                                    + ", "
                                    + ("artist_mbid" if has_amb else "NULL")
                                    + ", "
                                    + ("deezer_track_id" if has_dz else "NULL")
                                    + ", "
                                    + ("itunes_track_id" if has_it else "NULL")
                                    + " FROM catalog_tracks"
                                )
                                for tid, art, tit, rmb, amb, dz_id, it_id in conn.execute(sel).fetchall():
                                    if int(tid) in r6_tids:
                                        bl.add_blocked_track(
                                            artist=art,
                                            title=tit,
                                            rec_mbid=rmb,
                                            art_mbid=amb,
                                            track_id=f"track:{int(tid)}",
                                            deezer_track_id=dz_id,
                                            itunes_track_id=it_id,
                                        )
                if cat == "ug1k":
                    ct_cols = {
                        r[1] for r in conn.execute("PRAGMA table_info(catalog_tracks)").fetchall()
                    }
                    all_rows: list[tuple[Any, ...]] = []
                    if include_ug1k_meta:
                        # Block text/MBID/track-ID metadata across ALL ug1k catalog_tracks rows (zero metadata bypass).
                        has_tid = "track_id" in ct_cols
                        has_rmb = "recording_mbid" in ct_cols
                        has_amb = "artist_mbid" in ct_cols
                        has_dz = "deezer_track_id" in ct_cols
                        has_it = "itunes_track_id" in ct_cols
                        sel_ug = (
                            "SELECT "
                            + ("track_id" if has_tid else "NULL")
                            + ", artist, title, "
                            + ("recording_mbid" if has_rmb else "NULL")
                            + ", "
                            + ("artist_mbid" if has_amb else "NULL")
                            + ", "
                            + ("deezer_track_id" if has_dz else "NULL")
                            + ", "
                            + ("itunes_track_id" if has_it else "NULL")
                            + " FROM catalog_tracks"
                        )
                        all_rows = conn.execute(sel_ug).fetchall()
                        for tid, art, tit, rmb, amb, dz_id, it_id in all_rows:
                            bl.add_blocked_track(
                                artist=art,
                                title=tit,
                                rec_mbid=rmb,
                                art_mbid=amb,
                                track_id=(f"ug1k:track:{int(tid)}" if tid is not None else None),
                                deezer_track_id=dz_id,
                                itunes_track_id=it_id,
                            )
                    if block_ug1k_eval_tracks:
                        # Scope positional ug1k catalog indices strictly to chunk_status='ok' rows
                        # (matching the 17,303 embedded ug1k catalog order).
                        if "chunk_status" in ct_cols:
                            order_clause = " ORDER BY track_id" if "track_id" in ct_cols else ""
                            ok_rows = conn.execute(
                                f"SELECT 1 FROM catalog_tracks WHERE chunk_status = 'ok'{order_clause}"
                            ).fetchall()
                            n_ok = len(ok_rows)
                        else:
                            n_ok = len(all_rows)
                        bl.blocked_track_indices["ug1k"].update(range(n_ok))
            finally:
                conn.close()
            bl.loaded_sources.append(str(dbp))

        # 4. Personal `library.db` (strictly mode=ro): always isolate personal user handles
        lib_db = root / "library.db"
        if lib_db.is_file():
            conn = _open_sqlite_ro(lib_db)
            try:
                bl.add_blocked_user(username="personal_library")
                bl.add_blocked_user(username="local_personal_user")
                # Discover personal Last.fm/ListenBrainz handles from local export filenames & meta table
                for csv_p in sorted(root.glob("lastfm_*.csv")):
                    handle = csv_p.stem[len("lastfm_") :].strip()
                    if handle:
                        bl.add_blocked_user(username=handle)
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "meta" in tables:
                    for k, v in conn.execute("SELECT key, value FROM meta").fetchall():
                        if k and any(tok in str(k).lower() for tok in ("user", "handle", "account")) and v:
                            bl.add_blocked_user(username=str(v))
                if block_personal_library_tracks and "tracks" in tables:
                    for art, tit in conn.execute("SELECT artist, title FROM tracks").fetchall():
                        bl.add_blocked_track(artist=art, title=tit)
            finally:
                conn.close()
            bl.loaded_sources.append(str(lib_db))

        # 5. Sealed Spotify MPD eval split playlists & slices
        mpd_npz = root / "academic_suite/spotify_mpd_sealed/sealed_mpd_split.npz"
        if mpd_npz.is_file():
            with np.load(mpd_npz, allow_pickle=True) as z:
                for k in ("tr_pids", "va_pids", "te_pids", "train_pids", "val_pids", "test_pids", "pids"):
                    if k in z:
                        for pid in z[k]:
                            bl.add_blocked_user(mpd_pid=int(pid))
            bl.loaded_sources.append(str(mpd_npz))

        mpd_man = root / "academic_suite/spotify_mpd_sealed/sealed_mpd_manifest.json"
        if mpd_man.is_file():
            mm = json.loads(mpd_man.read_text(encoding="utf-8"))
            for sl in mm.get("slices_used", []) + mm.get("disjoint_slices", []):
                bl.blocked_mpd_slices.add(str(sl))
            bl.loaded_sources.append(str(mpd_man))

        # 6. MagnaTagATune (MTT) academic benchmark clips (read-only)
        mtt_csv = root / "academic_suite/mtt/clip_info_final.csv"
        if block_mtt_eval_tracks and mtt_csv.is_file():
            with mtt_csv.open("r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    art = row.get("artist") or ""
                    tit = row.get("title") or ""
                    if art or tit:
                        bl.add_blocked_track(artist=art or None, title=tit or None)
            bl.loaded_sources.append(str(mtt_csv))

        # 7. Wave-4 external track-ID + artist blocklist (namespaced deezer/itunes IDs + union MBIDs + artists).
        # Gate strictly on `include_ug1k_meta` because wave4_blocklist.json is a p6 + ug1k union:
        # foreign-only ug1k checks (`include_ug1k_meta=False`) must never self-wipe ug1k's own catalog.
        w4_bl = root / "wave4_expansion/wave4_blocklist.json"
        if include_ug1k_meta and w4_bl.is_file():
            w4_d = json.loads(w4_bl.read_text(encoding="utf-8"))
            for dz_id in w4_d.get("blocked_deezer_track_ids", []):
                bl.add_blocked_track(deezer_track_id=dz_id)
            for it_id in w4_d.get("blocked_itunes_track_ids", []):
                bl.add_blocked_track(itunes_track_id=it_id)
            for m in w4_d.get("blocked_recording_mbids", []):
                if m:
                    bl.blocked_rec_mbids.add(str(m).strip().lower())
            for am in w4_d.get("blocked_artist_mbids", []):
                amb_l = str(am).strip().lower()
                if amb_l and amb_l not in MUSICBRAINZ_SPA_MBIDS:
                    bl.blocked_art_mbids.add(amb_l)
            for da in w4_d.get("blocked_deezer_artist_ids", []):
                das = str(da).strip()
                if das and das.lower() != "none":
                    bl.blocked_deezer_artist_ids.add(das)
            for ia in w4_d.get("blocked_itunes_artist_ids", []):
                ias = str(ia).strip()
                if ias and ias.lower() != "none":
                    bl.blocked_itunes_artist_ids.add(ias)
            # Import Wave-4 artist blocks + stopword closure ("the"+ck, ck+"the") matching wave4.py
            for a_tok in w4_d.get("blocked_artists", []):
                na = normalize_artist(str(a_tok))
                if na:
                    bl.blocked_artists_norm.add(na)
                    ck = collapse_artist_text(na)
                    if ck:
                        bl.blocked_artists_collapsed.add(ck)
                        bl.blocked_artists_collapsed.add("the" + ck)
                        bl.blocked_artists_collapsed.add(ck + "the")
            for ck_raw in w4_d.get("blocked_artists_collapsed", []):
                ck = str(ck_raw).strip().lower()
                if ck:
                    bl.blocked_artists_collapsed.add(ck)
                    bl.blocked_artists_collapsed.add("the" + ck)
                    bl.blocked_artists_collapsed.add(ck + "the")
            for eb_raw in w4_d.get("blocked_ensemble_bases", []):
                eb = normalize_artist(str(eb_raw))
                if eb:
                    bl.blocked_artists_norm.add(eb)
                    ck = collapse_artist_text(eb)
                    if ck:
                        bl.blocked_artists_collapsed.add(ck)
                        bl.blocked_artists_collapsed.add("the" + ck)
                        bl.blocked_artists_collapsed.add(ck + "the")
            bl.loaded_sources.append(str(w4_bl))

        return bl


# ---------------------------------------------------------------------------
# 100k+ Catalog Manifest Index & Zero-Leakage Canonical Matcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CatalogTrackMeta:
    """Canonical track metadata bound to an integer catalog row index `0..N-1`."""

    idx: int
    track_id: str
    stem: str = ""
    artist: str = ""
    title: str = ""
    rec_mbid: str = ""
    art_mbid: str = ""
    artist_id: int = -1
    has_verified_metadata: bool = True
    rejected_by_clean_mask: bool = False


def _iter_manifest_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Read rows from a JSONL or JSON catalog manifest strictly read-only."""
    suf = path.suffix.lower()
    if suf == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
        return
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                yield item
            elif isinstance(item, str):
                yield {"track_id": item}
    elif isinstance(raw, dict):
        if isinstance(raw.get("tracks"), list):
            for item in raw["tracks"]:
                if isinstance(item, dict):
                    yield item
        elif isinstance(raw.get("track_ids"), list):
            for tid in raw["track_ids"]:
                yield {"track_id": str(tid)}
        elif isinstance(raw.get("keys"), list):
            for k in raw["keys"]:
                yield {"track_id": str(k)}


def _load_order_keys(order_manifest: str | Path) -> list[str]:
    """Load exact ordered catalog track IDs from a JSON manifest, JSON list, text file, or `.npz`."""
    p = Path(order_manifest)
    if not p.is_file():
        raise FileNotFoundError(f"Catalog order manifest not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key_name = "track_ids" if "track_ids" in z else ("keys" if "keys" in z else None)
            if key_name is None:
                raise ValueError(f"Catalog order npz missing 'track_ids'/'keys': {p}")
            return [str(k) for k in z[key_name].tolist()]
    if suf == ".jsonl":
        keys: list[str] = []
        for row in _iter_manifest_rows(p):
            k = str(row.get("track_id") or row.get("stem") or "").strip()
            if k:
                keys.append(k)
        return keys
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, dict):
            for field_name in ("track_ids", "keys", "present_keys"):
                vals = raw.get(field_name)
                if isinstance(vals, list) and vals:
                    return [str(x) for x in vals]
            if isinstance(raw.get("tracks"), list):
                return [
                    str(r.get("track_id") or r.get("stem") or "")
                    for r in raw["tracks"]
                    if isinstance(r, dict) and (r.get("track_id") or r.get("stem"))
                ]
        raise ValueError(f"Could not extract ordered track_ids/keys from JSON manifest: {p}")
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class CatalogManifestIndex:
    """Canonical multi-key lookup (`track_id` / `stem` / `mbid` / `artist+title`) for a `100k+` catalog."""

    def __init__(
        self,
        tracks: Sequence[CatalogTrackMeta],
        *,
        catalog_name: str = "wave34_100k",
        source_paths: Sequence[str] = (),
    ):
        self.catalog_name = str(catalog_name)
        self.source_paths = list(source_paths)
        self.tracks: list[CatalogTrackMeta] = list(tracks)
        self.n_tracks = len(self.tracks)
        self.track_ids: list[str] = [t.track_id for t in self.tracks]
        self.manifest_sha256: str = hashlib.sha256(
            "\n".join(self.track_ids).encode("utf-8")
        ).hexdigest()

        self.track_id_to_idx: dict[str, int] = {}
        self.rec_mbid_to_idx: dict[str, int] = {}
        self.artist_title_norm_to_idx: dict[str, int] = {}
        self.artist_title_collapsed_to_idx: dict[str, int] = {}

        artist_ids = np.full(self.n_tracks, -1, dtype=np.int64)
        updated_tracks: list[CatalogTrackMeta] = []

        # Build canonical artist_ids using split_artists + non-SPA artist_mbid union-find
        # so collaborations (`feat.`, `&`) and MBID-linked aliases share the same canonical artist ID.
        n_m = len(self.tracks)
        uf_parent = list(range(n_m))

        def _uf_find(x: int) -> int:
            while uf_parent[x] != x:
                uf_parent[x] = uf_parent[uf_parent[x]]
                x = uf_parent[x]
            return x

        def _uf_union(a: int, b: int) -> None:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                if ra < rb:
                    uf_parent[rb] = ra
                else:
                    uf_parent[ra] = rb

        first_by_explicit: dict[int, int] = {}
        first_by_token: dict[str, int] = {}
        first_by_mbid: dict[str, int] = {}
        for pos, meta in enumerate(self.tracks):
            if meta.artist_id >= 0:
                prev = first_by_explicit.get(int(meta.artist_id))
                if prev is None:
                    first_by_explicit[int(meta.artist_id)] = pos
                else:
                    _uf_union(prev, pos)
            if meta.artist:
                toks = _textnorm_split_artists(meta.artist)
                if not toks:
                    na_tok = normalize_artist(meta.artist)
                    if na_tok:
                        toks = [na_tok]
                for tok in toks:
                    ntok = normalize_artist(tok)
                    if not ntok:
                        continue
                    prev = first_by_token.get(ntok)
                    if prev is None:
                        first_by_token[ntok] = pos
                    else:
                        _uf_union(prev, pos)
            amb = meta.art_mbid.strip().lower() if meta.art_mbid else ""
            if amb and amb not in MUSICBRAINZ_SPA_MBIDS:
                prev = first_by_mbid.get(amb)
                if prev is None:
                    first_by_mbid[amb] = pos
                else:
                    _uf_union(prev, pos)

        root_to_aid: dict[int, int] = {}
        for pos, meta in enumerate(self.tracks):
            idx = int(meta.idx)
            if meta.track_id:
                self.track_id_to_idx.setdefault(meta.track_id, idx)
                self.track_id_to_idx.setdefault(f"track:{meta.track_id}", idx)
            if meta.stem:
                self.track_id_to_idx.setdefault(meta.stem, idx)
            rmb = meta.rec_mbid.strip().lower() if meta.rec_mbid else ""
            if rmb:
                self.rec_mbid_to_idx.setdefault(rmb, idx)

            na = normalize_artist(meta.artist) if meta.artist else ""
            nt = normalize_title(meta.title) if meta.title else ""
            if na and nt:
                self.artist_title_norm_to_idx.setdefault(f"{na}|||{nt}", idx)
                ca = collapse_artist_text(na)
                if ca:
                    self.artist_title_collapsed_to_idx.setdefault(f"{ca}|||{nt}", idx)

            r = _uf_find(pos)
            if meta.artist_id >= 0 and r not in root_to_aid:
                root_to_aid[r] = int(meta.artist_id)
            aid = root_to_aid.get(r)
            if aid is None:
                # Allocate next unused non-negative artist ID
                aid = len(root_to_aid)
                while aid in root_to_aid.values():
                    aid += 1
                root_to_aid[r] = aid
            artist_ids[idx] = aid
            updated_tracks.append(
                CatalogTrackMeta(
                    idx=idx,
                    track_id=meta.track_id,
                    stem=meta.stem,
                    artist=meta.artist,
                    title=meta.title,
                    rec_mbid=rmb,
                    art_mbid=meta.art_mbid.strip().lower() if meta.art_mbid else "",
                    artist_id=aid,
                    has_verified_metadata=bool(meta.has_verified_metadata),
                    rejected_by_clean_mask=bool(meta.rejected_by_clean_mask),
                )
            )

        self.tracks = updated_tracks
        self.artist_ids = artist_ids
        self.n_unverified_metadata = sum(1 for t in self.tracks if not t.has_verified_metadata)
        self.n_clean_mask_rejected = sum(1 for t in self.tracks if t.rejected_by_clean_mask)

    @classmethod
    def from_manifests(
        cls,
        manifest_paths: Sequence[str | Path] = (),
        *,
        order_manifest: str | Path | None = None,
        clean_mask_json: str | Path | None = None,
        catalog_name: str = "wave34_100k",
    ) -> CatalogManifestIndex:
        """Build a canonical `CatalogManifestIndex` aligned 1:1 with `order_manifest` (or manifest concatenation)."""
        keep_stems: set[str] | None = None
        drop_stems: set[str] = set()
        if clean_mask_json is not None:
            cm = json.loads(Path(clean_mask_json).read_text(encoding="utf-8"))
            ks = cm.get("keep_stems")
            if isinstance(ks, list) and ks:
                keep_stems = {str(s) for s in ks}
            dr = cm.get("drop_reasons_by_stem")
            if isinstance(dr, dict):
                drop_stems.update(str(s) for s in dr.keys())
            ds = cm.get("drop_stems")
            if isinstance(ds, list):
                drop_stems.update(str(s) for s in ds)

        meta_by_key: dict[str, dict[str, Any]] = {}
        clean_mask_rejected_keys: set[str] = set(drop_stems)
        ordered_rows: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        sources: list[str] = []
        if order_manifest is not None:
            sources.append(str(order_manifest))

        for mp in manifest_paths:
            p = Path(mp)
            if not p.is_file():
                raise FileNotFoundError(f"Catalog metadata manifest not found: {p}")
            sources.append(str(p))
            for row in _iter_manifest_rows(p):
                tid = str(row.get("track_id") or row.get("key") or "").strip()
                stem = str(row.get("stem") or "").strip()
                is_clean_rejected = False
                if (stem and stem in drop_stems) or (tid and tid in drop_stems):
                    is_clean_rejected = True
                elif keep_stems is not None and p.name == "wave3_audio_manifest.jsonl":
                    if stem and stem not in keep_stems:
                        is_clean_rejected = True
                if is_clean_rejected:
                    if stem:
                        clean_mask_rejected_keys.add(stem)
                    if tid:
                        clean_mask_rejected_keys.add(tid)
                        clean_mask_rejected_keys.add(f"track:{tid}")
                primary_key = tid or stem
                if not primary_key:
                    continue
                # Always preserve row metadata in meta_by_key (even for clean-mask-rejected stems)
                # so order_manifest rows are never stripped of metadata and passed through unblocked.
                if tid:
                    meta_by_key.setdefault(tid, row)
                    meta_by_key.setdefault(f"track:{tid}", row)
                if stem:
                    meta_by_key.setdefault(stem, row)
                if not is_clean_rejected and primary_key not in seen_keys:
                    seen_keys.add(primary_key)
                    ordered_rows.append(row)

        def _row_to_meta(idx: int, key: str, row: dict[str, Any] | None) -> CatalogTrackMeta:
            r = row or {}
            tid = str(r.get("track_id") or key).strip()
            stem = str(r.get("stem") or (key if key != tid else "")).strip()
            art = str(r.get("artist_raw") or r.get("artist") or r.get("norm_artist") or "").strip()
            tit = str(r.get("title_raw") or r.get("title") or r.get("norm_title") or "").strip()
            rmb = str(r.get("recording_mbid") or r.get("rec_mbid") or "").strip().lower()
            amb = str(r.get("artist_mbid") or r.get("art_mbid") or "").strip().lower()
            has_meta = (row is not None) and bool(art or tit or rmb or amb)
            is_cm_rej = bool(
                (key and key in clean_mask_rejected_keys)
                or (tid and tid in clean_mask_rejected_keys)
                or (stem and stem in clean_mask_rejected_keys)
            )
            return CatalogTrackMeta(
                idx=idx,
                track_id=tid,
                stem=stem,
                artist=art,
                title=tit,
                rec_mbid=rmb,
                art_mbid=amb,
                has_verified_metadata=has_meta,
                rejected_by_clean_mask=is_cm_rej,
            )

        tracks: list[CatalogTrackMeta] = []
        if order_manifest is not None:
            order_keys = _load_order_keys(order_manifest)
            if not order_keys:
                raise ValueError(f"Catalog order manifest is empty: {order_manifest}")
            for idx, key in enumerate(order_keys):
                row = meta_by_key.get(key)
                if row is None and key.startswith("track:"):
                    row = meta_by_key.get(key.split(":", 1)[1])
                tracks.append(_row_to_meta(idx, key, row))
        else:
            if not ordered_rows:
                raise ValueError("No catalog tracks loaded; supply order_manifest and/or manifest_paths")
            for idx, row in enumerate(ordered_rows):
                key = str(row.get("track_id") or row.get("stem") or f"idx:{idx}")
                tracks.append(_row_to_meta(idx, key, row))

        return cls(tracks, catalog_name=catalog_name, source_paths=sources)

    def resolve(
        self,
        *,
        track_id: str | None = None,
        rec_mbid: str | None = None,
        artist: str | None = None,
        title: str | None = None,
    ) -> int | None:
        """Resolve an external track reference to its exact catalog index `0..N-1` (or `None`)."""
        if track_id:
            tid = str(track_id).strip()
            idx = self.track_id_to_idx.get(tid)
            if idx is not None:
                return idx
        if rec_mbid:
            rmb = str(rec_mbid).strip().lower()
            idx = self.rec_mbid_to_idx.get(rmb)
            if idx is not None:
                return idx
        if artist and title:
            na = normalize_artist(artist)
            nt = normalize_title(title)
            if na and nt:
                idx = self.artist_title_norm_to_idx.get(f"{na}|||{nt}")
                if idx is not None:
                    return idx
                ca = collapse_artist_text(na)
                if ca:
                    idx = self.artist_title_collapsed_to_idx.get(f"{ca}|||{nt}")
                    if idx is not None:
                        return idx
        return None

    def get_meta(self, idx: int) -> CatalogTrackMeta | None:
        if 0 <= int(idx) < self.n_tracks:
            return self.tracks[int(idx)]
        return None

    def apply_zero_leakage_blocklist(
        self,
        blocklist: ZeroLeakageBlocklist,
        *,
        catalog_name: str | None = None,
        block_unverified_metadata: bool = True,
    ) -> dict[str, Any]:
        """Enforce full `ZeroLeakageBlocklist` across all `N` catalog items (fail-closed on missing metadata & clean-mask rejects)."""
        cat = str(catalog_name or self.catalog_name)
        cat_blocked_tracks = blocklist.blocked_track_indices.setdefault(cat, set())
        cat_blocked_artists = blocklist.blocked_artist_ids.setdefault(cat, set())
        reasons: Counter[str] = Counter()
        n_blocked = 0
        n_unverified_blocked = 0
        n_clean_mask_blocked = 0
        for meta in self.tracks:
            is_blk, rsn = blocklist.is_track_blocked(
                catalog=cat,
                track_idx=meta.idx,
                artist_id=meta.artist_id if meta.artist_id >= 0 else None,
                artist=meta.artist or None,
                title=meta.title or None,
                rec_mbid=meta.rec_mbid or None,
                art_mbid=meta.art_mbid or None,
                track_id=meta.track_id or None,
                stem=meta.stem or None,
            )
            if is_blk:
                cat_blocked_tracks.add(int(meta.idx))
                if meta.artist_id >= 0:
                    cat_blocked_artists.add(int(meta.artist_id))
                reasons[rsn] += 1
                n_blocked += 1
                continue
            if meta.rejected_by_clean_mask:
                cat_blocked_tracks.add(int(meta.idx))
                reasons["rejected_by_clean_mask"] += 1
                n_blocked += 1
                n_clean_mask_blocked += 1
                continue
            if block_unverified_metadata and not meta.has_verified_metadata:
                cat_blocked_tracks.add(int(meta.idx))
                reasons["unverified_missing_metadata"] += 1
                n_blocked += 1
                n_unverified_blocked += 1
        return {
            "catalog_name": cat,
            "n_catalog_tracks": int(self.n_tracks),
            "n_blocked_tracks": int(n_blocked),
            "n_clean_tracks": int(self.n_tracks - n_blocked),
            "n_unverified_blocked": int(n_unverified_blocked),
            "n_clean_mask_blocked": int(n_clean_mask_blocked),
            "blocked_by_reason": dict(reasons),
            "manifest_sha256": self.manifest_sha256,
            "source_paths": list(self.source_paths),
        }


# ---------------------------------------------------------------------------
# Sequence Event Schema & Multi-Source Streaming Iterators
# ---------------------------------------------------------------------------


@dataclass
class InteractionEvent:
    """Single user-track interaction with optional real timestamp and completion/skip ratio."""

    item_idx: int
    play_count: float = 1.0
    timestamp: float | None = None
    completion_ratio: float | None = None  # real [0.0, 1.0] if observed, else None
    artist_id: int | None = None
    artist: str | None = None
    title: str | None = None
    rec_mbid: str | None = None
    art_mbid: str | None = None
    extra_art_mbids: tuple[str, ...] = ()
    track_id: str | None = None
    stem: str | None = None


@dataclass
class UserSequenceRecord:
    """Unified multi-source user interaction history before causal split and shard packing."""

    user_key: str
    source_name: str
    catalog: str
    events: list[InteractionEvent]
    orig_user_id: int | None = None
    mpd_pid: int | None = None
    mpd_slice: str | None = None
    has_real_timestamps: bool = False


def iter_wave3_surgical_csr(
    npz_path: str | Path,
    *,
    catalog: str = "p6",
    max_users: int | None = None,
    min_interactions: int = 4,
) -> Iterator[UserSequenceRecord]:
    """Stream track-level users from local Wave 3 surgical CSR matrix (`external_lb_wave3_*`)."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as z:
        t_ptr = z["t_ptr"]
        t_idx = z["t_idx"]
        t_cnt = z["t_cnt"]
        t_src = z["t_source_id"] if "t_source_id" in z else np.zeros(len(t_ptr) - 1, dtype=np.int8)
        track_artist_id = z["track_artist_id"] if "track_artist_id" in z else None
        train_orig_ids = z["train_orig_ids"] if "train_orig_ids" in z else None

        n_users = len(t_ptr) - 1
        limit = min(n_users, int(max_users)) if max_users is not None else n_users

        for u in range(limit):
            s = int(t_ptr[u])
            e = int(t_ptr[u + 1])
            if (e - s) < int(min_interactions):
                continue
            src_id = int(t_src[u])
            src_name = ID_TO_SOURCE_NAME.get(src_id, f"source_{src_id}")
            orig_id = int(train_orig_ids[u]) if (train_orig_ids is not None and src_id == 0 and u < len(train_orig_ids)) else None
            items = t_idx[s:e]
            cnts = t_cnt[s:e]
            events = [
                InteractionEvent(
                    item_idx=int(it),
                    play_count=float(max(int(c), 1)),
                    timestamp=None,
                    completion_ratio=None,
                    artist_id=int(track_artist_id[int(it)]) if track_artist_id is not None and 0 <= int(it) < len(track_artist_id) else None,
                )
                for it, c in zip(items, cnts)
            ]
            yield UserSequenceRecord(
                user_key=f"{catalog}:{src_name}:u{u}",
                source_name=src_name,
                catalog=catalog,
                events=events,
                orig_user_id=orig_id,
                has_real_timestamps=False,
            )


def iter_remapped_surgical_csr(
    npz_path: str | Path,
    corpus_sqlite: str | Path,
    *,
    catalog_index: CatalogManifestIndex,
    source_catalog: str = "p6",
    emb_keys: Sequence[str] | None = None,
    max_users: int | None = None,
    min_interactions: int = 4,
) -> Iterator[UserSequenceRecord]:
    """Stream local surgical CSR users remapped onto a `CatalogManifestIndex` via read-only `corpus.sqlite`."""
    con = _open_sqlite_ro(Path(corpus_sqlite))
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(catalog_tracks)").fetchall()}
        has_rmb = "recording_mbid" in cols
        has_amb = "artist_mbid" in cols
        has_cs = "chunk_status" in cols
        sel = (
            "SELECT track_id, artist, title, "
            + ("recording_mbid" if has_rmb else "NULL")
            + ", "
            + ("artist_mbid" if has_amb else "NULL")
            + " FROM catalog_tracks"
            + (" WHERE chunk_status = 'ok'" if has_cs else "")
            + (" ORDER BY track_id" if "track_id" in cols else "")
        )
        rows = con.execute(sel).fetchall()
    finally:
        con.close()

    by_tid: dict[str, tuple[str, str, str, str]] = {}
    ordered_meta: list[tuple[str, str, str, str]] = []
    for tid, art, tit, rmb, amb in rows:
        rec = (str(art or ""), str(tit or ""), str(rmb or ""), str(amb or ""))
        by_tid[str(tid)] = rec
        by_tid[f"track:{tid}"] = rec
        ordered_meta.append(rec)

    src_to_dst: dict[int, int] = {}
    if emb_keys is not None:
        for src_idx, key in enumerate(emb_keys):
            art, tit, rmb, _amb = by_tid.get(str(key), ("", "", "", ""))
            dst_idx = catalog_index.resolve(track_id=str(key), rec_mbid=rmb or None, artist=art or None, title=tit or None)
            if dst_idx is not None:
                src_to_dst[int(src_idx)] = int(dst_idx)
    else:
        for src_idx, (art, tit, rmb, _amb) in enumerate(ordered_meta):
            dst_idx = catalog_index.resolve(rec_mbid=rmb or None, artist=art or None, title=tit or None)
            if dst_idx is not None:
                src_to_dst[int(src_idx)] = int(dst_idx)

    if not src_to_dst:
        return

    for rec in iter_wave3_surgical_csr(
        npz_path,
        catalog=source_catalog,
        max_users=max_users,
        min_interactions=1,
    ):
        remapped_evs: list[InteractionEvent] = []
        for ev in rec.events:
            dst_idx = src_to_dst.get(int(ev.item_idx))
            if dst_idx is None:
                continue
            meta = catalog_index.get_meta(dst_idx)
            remapped_evs.append(
                InteractionEvent(
                    item_idx=dst_idx,
                    play_count=ev.play_count,
                    timestamp=ev.timestamp,
                    completion_ratio=ev.completion_ratio,
                    artist_id=meta.artist_id if (meta is not None and meta.artist_id >= 0) else None,
                    artist=meta.artist if meta is not None else ev.artist,
                    title=meta.title if meta is not None else ev.title,
                    rec_mbid=(meta.rec_mbid or None) if meta is not None else ev.rec_mbid,
                    art_mbid=(meta.art_mbid or None) if meta is not None else ev.art_mbid,
                    track_id=(meta.track_id or None) if meta is not None else ev.track_id,
                    stem=(meta.stem or None) if meta is not None else ev.stem,
                )
            )
        if len(remapped_evs) >= int(min_interactions):
            yield UserSequenceRecord(
                user_key=rec.user_key,
                source_name=rec.source_name,
                catalog=catalog_index.catalog_name,
                events=remapped_evs,
                orig_user_id=rec.orig_user_id,
                mpd_pid=rec.mpd_pid,
                mpd_slice=rec.mpd_slice,
                has_real_timestamps=rec.has_real_timestamps,
            )


def _open_text_maybe_compressed(path: Path):
    suf = path.suffix.lower()
    if suf == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if suf == ".bz2":
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def iter_lfm2b_tsv(
    tsv_path: str | Path,
    *,
    track_lookup: Mapping[str, int] | None = None,
    catalog_index: CatalogManifestIndex | None = None,
    catalog: str = "lfm2b",
    max_users: int | None = None,
) -> Iterator[UserSequenceRecord]:
    """Streaming ingest hook for `LFM-2b` (`user_id\\ttrack_id\\ttimestamp[\\tcompletion_ratio[\\tartist\\ttitle]]`)."""
    p = Path(tsv_path)
    eff_catalog = catalog_index.catalog_name if catalog_index is not None else catalog
    by_user: dict[str, list[InteractionEvent]] = defaultdict(list)
    with _open_text_maybe_compressed(p) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("user_id"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            uid, tid_raw, ts_raw = parts[0], parts[1], parts[2]
            art_raw = parts[4].strip() if len(parts) >= 6 and parts[4] else None
            tit_raw = parts[5].strip() if len(parts) >= 6 and parts[5] else None
            item_idx = track_lookup.get(tid_raw) if track_lookup is not None else None
            if item_idx is None and catalog_index is not None:
                item_idx = catalog_index.resolve(track_id=tid_raw, rec_mbid=tid_raw, artist=art_raw, title=tit_raw)
            if item_idx is None:
                continue
            try:
                ts = float(ts_raw)
            except ValueError:
                continue
            comp: float | None = None
            if len(parts) >= 4 and parts[3]:
                try:
                    comp = float(np.clip(float(parts[3]), 0.0, 1.0))
                except ValueError:
                    comp = None
            meta = catalog_index.get_meta(int(item_idx)) if catalog_index is not None else None
            by_user[uid].append(
                InteractionEvent(
                    item_idx=int(item_idx),
                    play_count=1.0,
                    timestamp=ts,
                    completion_ratio=comp,
                    artist_id=meta.artist_id if (meta is not None and meta.artist_id >= 0) else None,
                    artist=art_raw or (meta.artist if meta is not None and meta.artist else None),
                    title=tit_raw or (meta.title if meta is not None and meta.title else None),
                    rec_mbid=(meta.rec_mbid or None) if meta is not None else None,
                    art_mbid=(meta.art_mbid or None) if meta is not None else None,
                    track_id=(meta.track_id or None) if meta is not None else None,
                    stem=(meta.stem or None) if meta is not None else None,
                )
            )
            if max_users is not None and len(by_user) >= int(max_users) * 2:
                break

    emitted = 0
    for uid, evs in by_user.items():
        yield UserSequenceRecord(
            user_key=str(uid),
            source_name="lfm_2b_stream",
            catalog=eff_catalog,
            events=evs,
            has_real_timestamps=True,
        )
        emitted += 1
        if max_users is not None and emitted >= int(max_users):
            break


def iter_spotify_mpd_slices(
    slice_dir: str | Path,
    *,
    track_lookup: Mapping[str, int] | None = None,
    catalog_index: CatalogManifestIndex | None = None,
    catalog: str = "mpd",
    max_playlists: int | None = None,
) -> Iterator[UserSequenceRecord]:
    """Streaming ingest hook for Spotify MPD `mpd.slice.*.json` (with slice-level eval isolation)."""
    root = Path(slice_dir)
    eff_catalog = catalog_index.catalog_name if catalog_index is not None else catalog
    emitted = 0
    for jf in sorted(root.glob("mpd.slice.*.json")):
        slice_rel = f"data/{jf.name}"
        payload = json.loads(jf.read_text(encoding="utf-8"))
        for pl in payload.get("playlists", []):
            pid = int(pl["pid"])
            evs: list[InteractionEvent] = []
            for pos, tr in enumerate(pl.get("tracks", [])):
                uri = str(tr.get("track_uri", ""))
                art_name = tr.get("artist_name")
                trk_name = tr.get("track_name")
                item_idx = track_lookup.get(uri) if track_lookup is not None else None
                if item_idx is None and catalog_index is not None:
                    item_idx = catalog_index.resolve(track_id=uri, artist=art_name, title=trk_name)
                if item_idx is None:
                    continue
                meta = catalog_index.get_meta(int(item_idx)) if catalog_index is not None else None
                evs.append(
                    InteractionEvent(
                        item_idx=int(item_idx),
                        play_count=1.0,
                        timestamp=float(pos * 210.0),
                        completion_ratio=1.0,
                        artist_id=meta.artist_id if (meta is not None and meta.artist_id >= 0) else None,
                        artist=art_name or (meta.artist if meta is not None and meta.artist else None),
                        title=trk_name or (meta.title if meta is not None and meta.title else None),
                        rec_mbid=(meta.rec_mbid or None) if meta is not None else None,
                        art_mbid=(meta.art_mbid or None) if meta is not None else None,
                    )
                )
            if evs:
                yield UserSequenceRecord(
                    user_key=f"mpd_pid_{pid}",
                    source_name="spotify_mpd_full_stream",
                    catalog=eff_catalog,
                    events=evs,
                    mpd_pid=pid,
                    mpd_slice=slice_rel,
                    has_real_timestamps=False,
                )
                emitted += 1
                if max_playlists is not None and emitted >= int(max_playlists):
                    return


def iter_listenbrainz_jsonl(
    jsonl_path: str | Path,
    *,
    rec_mbid_lookup: Mapping[str, int] | None = None,
    catalog_index: CatalogManifestIndex | None = None,
    catalog: str = "listenbrainz",
    max_users: int | None = None,
) -> Iterator[UserSequenceRecord]:
    """Streaming ingest hook for ListenBrainz `.jsonl`/`.jsonl.gz` listens (preserves real skip ratios)."""
    p = Path(jsonl_path)
    eff_catalog = catalog_index.catalog_name if catalog_index is not None else catalog
    by_user: dict[str, list[InteractionEvent]] = defaultdict(list)
    with _open_text_maybe_compressed(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uname = str(row.get("user_name") or row.get("username") or "").strip()
            if not uname:
                continue
            tm = row.get("track_metadata", {}) or {}
            add = tm.get("additional_info", {}) or {}
            mbid = str(add.get("recording_mbid") or row.get("recording_mbid") or "").strip().lower()
            art_name = tm.get("artist_name")
            trk_name = tm.get("track_name")
            tid_raw = str(row.get("track_id") or add.get("track_id") or "").strip()
            item_idx = rec_mbid_lookup.get(mbid) if (rec_mbid_lookup is not None and mbid) else None
            if item_idx is None and catalog_index is not None:
                item_idx = catalog_index.resolve(
                    track_id=tid_raw or None,
                    rec_mbid=mbid or None,
                    artist=art_name,
                    title=trk_name,
                )
            if item_idx is None:
                continue
            ts = float(row.get("listened_at", 0.0))
            comp: float | None = None
            dur_ms = add.get("duration_ms")
            listened_ms = add.get("listened_ms") if add.get("listened_ms") is not None else row.get("listened_ms")
            if dur_ms is not None and listened_ms is not None and float(dur_ms) > 0.0:
                comp = float(np.clip(float(listened_ms) / float(dur_ms), 0.0, 1.0))
            elif "completion_ratio" in row and row["completion_ratio"] is not None:
                comp = float(np.clip(float(row["completion_ratio"]), 0.0, 1.0))
            meta = catalog_index.get_meta(int(item_idx)) if catalog_index is not None else None
            art_mbids_raw = add.get("artist_mbids")
            art_mbids_clean = [
                str(m).strip().lower()
                for m in (art_mbids_raw if isinstance(art_mbids_raw, list) else [])
                if m and str(m).strip().lower() not in MUSICBRAINZ_SPA_MBIDS
            ]
            art_mbid = art_mbids_clean[0] if art_mbids_clean else None
            extra_art_mbids = tuple(art_mbids_clean[1:]) if len(art_mbids_clean) > 1 else ()
            by_user[uname].append(
                InteractionEvent(
                    item_idx=int(item_idx),
                    play_count=1.0,
                    timestamp=ts,
                    completion_ratio=comp,
                    artist_id=meta.artist_id if (meta is not None and meta.artist_id >= 0) else None,
                    artist=art_name or (meta.artist if meta is not None and meta.artist else None),
                    title=trk_name or (meta.title if meta is not None and meta.title else None),
                    rec_mbid=mbid or ((meta.rec_mbid or None) if meta is not None else None),
                    art_mbid=art_mbid or ((meta.art_mbid or None) if meta is not None else None),
                    extra_art_mbids=extra_art_mbids,
                    track_id=(tid_raw or None) or ((meta.track_id or None) if meta is not None else None),
                    stem=(meta.stem or None) if meta is not None else None,
                )
            )
    for idx, (uname, evs) in enumerate(by_user.items()):
        if max_users is not None and idx >= int(max_users):
            break
        yield UserSequenceRecord(
            user_key=uname,
            source_name="listenbrainz_full_stream",
            catalog=eff_catalog,
            events=evs,
            has_real_timestamps=True,
        )


# ---------------------------------------------------------------------------
# Causal Sequence Packer & Memmap Shard Writer/Reader
# ---------------------------------------------------------------------------


@dataclass
class PackerConfig:
    """Configuration for deterministic zero-leakage memmap sequence packing."""

    seed: int = 2026
    shard_size_users: int = 50_000
    min_history_len: int = 3
    max_history_len: int = 256
    n_targets: int = 1
    split_mode: str = "next_item"  # "next_item" | "next_session"
    session_gap_sec: float = 1800.0  # 30 minutes defines a new listening session
    val_user_frac: float = 0.05
    test_user_frac: float = 0.05
    skip_threshold: float = 0.30
    synthetic_skip_rate: float = 0.0  # 0.0 => pure observed events; >0 => tagged synthetic skips
    n_catalog_items: int = 10_247  # used only when synthetic_skip_rate > 0
    strict_zero_leakage: bool = True
    # Full-track chronological K=6 section contract required for causal_heard_section_mask=True.
    # Set section_span_mode="single_chunk_preview" only when paired catalog embeddings come from
    # a single non-full-track chunk (and disable TasteXfmrConfig.causal_heard_section_mask=False).
    temporal_k: int = 6
    section_span_mode: str = "full_track_chronological"

    def __post_init__(self) -> None:
        if self.split_mode not in ("next_item", "next_session"):
            raise ValueError(f"split_mode must be 'next_item' or 'next_session', got {self.split_mode!r}")
        if self.min_history_len < 1 or self.max_history_len < self.min_history_len:
            raise ValueError("Invalid history length bounds")
        if self.n_targets < 1:
            raise ValueError("n_targets must be >= 1")
        if not (0.0 <= self.val_user_frac < 0.5 and 0.0 <= self.test_user_frac < 0.5):
            raise ValueError("val_user_frac and test_user_frac must be in [0, 0.5)")
        if not (0.0 <= self.synthetic_skip_rate <= 0.5):
            raise ValueError("synthetic_skip_rate must be in [0.0, 0.5]")
        assert_chronological_section_contract(
            self.section_span_mode,
            temporal_k=self.temporal_k,
            causal_heard_section_mask=False,
        )


def _deterministic_user_seed(global_seed: int, source_name: str, user_key: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{source_name}:{user_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _assign_user_split(global_seed: int, source_name: str, user_key: str, val_frac: float, test_frac: float) -> int:
    # P1-7: Hash strictly on normalized user_key (not source_name) so the same user across
    # ListenBrainz / Last.fm always lands in the same split with zero cross-source leakage.
    del source_name
    uk = normalize_text(user_key) or str(user_key).strip().lower()
    digest = hashlib.sha256(f"split:{global_seed}:{uk}".encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "little") / float(1 << 64)
    if u < val_frac:
        return SPLIT_VAL
    if u < (val_frac + test_frac):
        return SPLIT_TEST
    return SPLIT_TRAIN


def _flush_shard(shard_dir: Path, buf: dict[str, list[Any]]) -> dict[str, Any]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_users = len(buf["user_split"])
    np.save(shard_dir / "user_ptr.npy", np.asarray(buf["user_ptr"], dtype=np.int64))
    np.save(shard_dir / "target_ptr.npy", np.asarray(buf["target_ptr"], dtype=np.int64))
    np.save(shard_dir / "user_split.npy", np.asarray(buf["user_split"], dtype=np.uint8))
    np.save(shard_dir / "user_source.npy", np.asarray(buf["user_source"], dtype=np.uint8))
    np.save(shard_dir / "user_catalog.npy", np.asarray(buf["user_catalog"], dtype=np.uint16))
    np.save(shard_dir / "user_has_real_ts.npy", np.asarray(buf["user_has_real_ts"], dtype=np.uint8))
    np.save(shard_dir / "hist_item_idx.npy", np.asarray(buf["hist_item_idx"], dtype=np.int32))
    np.save(shard_dir / "hist_completion.npy", np.asarray(buf["hist_completion"], dtype=np.float16))
    # P1-7: Store hist_play_count in float32 so heavy-user counts (>65504) never overflow to inf!
    np.save(shard_dir / "hist_play_count.npy", np.asarray(buf["hist_play_count"], dtype=np.float32))
    np.save(shard_dir / "hist_recency_sec.npy", np.asarray(buf["hist_recency_sec"], dtype=np.float32))
    np.save(shard_dir / "hist_delta_prev_sec.npy", np.asarray(buf["hist_delta_prev_sec"], dtype=np.float32))
    np.save(shard_dir / "hist_session_boundary.npy", np.asarray(buf["hist_session_boundary"], dtype=np.uint8))
    np.save(shard_dir / "hist_is_synthetic_skip.npy", np.asarray(buf["hist_is_synthetic_skip"], dtype=np.uint8))
    np.save(shard_dir / "target_item_idx.npy", np.asarray(buf["target_item_idx"], dtype=np.int32))
    np.save(shard_dir / "target_completion.npy", np.asarray(buf["target_completion"], dtype=np.float16))

    return {
        "shard_name": shard_dir.name,
        "n_users": n_users,
        "n_hist_events": len(buf["hist_item_idx"]),
        "n_target_events": len(buf["target_item_idx"]),
    }


def _new_shard_buffer() -> dict[str, list[Any]]:
    return {
        "user_ptr": [0],
        "target_ptr": [0],
        "user_split": [],
        "user_source": [],
        "user_catalog": [],
        "user_has_real_ts": [],
        "hist_item_idx": [],
        "hist_completion": [],
        "hist_play_count": [],
        "hist_recency_sec": [],
        "hist_delta_prev_sec": [],
        "hist_session_boundary": [],
        "hist_is_synthetic_skip": [],
        "target_item_idx": [],
        "target_completion": [],
    }


def pack_user_sequences(
    records: Iterable[UserSequenceRecord],
    output_dir: str | Path,
    *,
    blocklist: ZeroLeakageBlocklist,
    cfg: PackerConfig | None = None,
    catalog_track_artist_ids: Mapping[str, Sequence[int] | np.ndarray] | None = None,
    catalog_manifest_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack multi-source user interaction sequences into zero-leakage memmap shards + `manifest.json`."""
    pc = cfg if cfg is not None else PackerConfig()
    out = Path(output_dir)
    shards_root = out / "shards"
    shards_root.mkdir(parents=True, exist_ok=True)

    rejected_users: Counter[str] = Counter()
    rejected_events: Counter[str] = Counter()
    per_source_users: Counter[str] = Counter()
    per_catalog_users: Counter[str] = Counter()
    split_counts: Counter[int] = Counter()

    catalog_name_to_id: dict[str, int] = dict(CATALOG_NAME_TO_ID)

    def _get_catalog_id(cat_name: str) -> int:
        c_key = str(cat_name)
        if c_key not in catalog_name_to_id:
            catalog_name_to_id[c_key] = max(catalog_name_to_id.values(), default=-1) + 1
        return int(catalog_name_to_id[c_key])

    seen_users_packed: set[str] = set()
    seen_orig_ids_packed: set[int] = set()
    seen_mpd_pids_packed: set[int] = set()
    seen_mpd_slices_packed: set[str] = set()
    seen_items_by_catalog: dict[str, set[int]] = defaultdict(set)
    seen_artist_ids_by_catalog: dict[str, set[int]] = defaultdict(set)
    seen_artists_norm: set[str] = set()
    seen_artists_collapsed: set[str] = set()
    seen_artist_titles_norm: set[str] = set()
    seen_artist_titles_collapsed: set[str] = set()
    seen_rec_mbids: set[str] = set()
    seen_art_mbids: set[str] = set()
    seen_track_ids: set[str] = set()

    # Track -> artist mapping for enforcing blocked_artist_ids during synthetic skip sampling
    cat_art_arrays: dict[str, np.ndarray] = {
        str(k): np.asarray(v, dtype=np.int64) for k, v in (catalog_track_artist_ids or {}).items()
    }
    observed_item_artist: dict[str, dict[int, int]] = defaultdict(dict)

    def _lookup_artist_id(catalog: str, item_idx: int) -> int | None:
        arr = cat_art_arrays.get(catalog)
        if arr is not None and 0 <= item_idx < len(arr):
            return int(arr[item_idx])
        return observed_item_artist[catalog].get(item_idx)

    def _record_packed_event_audit(catalog: str, ev: InteractionEvent) -> None:
        seen_items_by_catalog[catalog].add(int(ev.item_idx))
        aid = ev.artist_id if ev.artist_id is not None else _lookup_artist_id(catalog, int(ev.item_idx))
        if aid is not None:
            seen_artist_ids_by_catalog[catalog].add(int(aid))
        if ev.artist or ev.title:
            nks, cks = extract_artist_keys(ev.artist, title=ev.title, include_extra_splits=True)
            seen_artists_norm.update(nks)
            seen_artists_collapsed.update(cks)
            if ev.title:
                nt = normalize_title(ev.title)
                if nt:
                    for nk in nks:
                        seen_artist_titles_norm.add(f"{nk}|||{nt}")
                    for ck in cks:
                        seen_artist_titles_collapsed.add(f"{ck}|||{nt}")
        if ev.rec_mbid:
            seen_rec_mbids.add(str(ev.rec_mbid).strip().lower())
        if ev.art_mbid:
            seen_art_mbids.add(str(ev.art_mbid).strip().lower())
        if ev.track_id or ev.stem:
            seen_track_ids.update(_expand_canonical_track_id_aliases(track_id=ev.track_id, stem=ev.stem))

    buf = _new_shard_buffer()
    shard_metas: list[dict[str, Any]] = []
    total_users = 0
    total_hist_events = 0
    total_target_events = 0
    total_real_skips = 0
    total_synth_skips = 0

    for rec in records:
        u_blocked, u_reason = blocklist.is_user_blocked(
            rec.user_key,
            orig_user_id=rec.orig_user_id,
            mpd_pid=rec.mpd_pid,
            mpd_slice=rec.mpd_slice,
        )
        if u_blocked:
            rejected_users[u_reason] += 1
            continue

        # Filter events strictly against eval track/artist/MBID blocklist
        clean_evs: list[InteractionEvent] = []
        for ev in rec.events:
            if ev.artist_id is not None:
                observed_item_artist[rec.catalog][int(ev.item_idx)] = int(ev.artist_id)
            ev_artist_id = ev.artist_id if ev.artist_id is not None else _lookup_artist_id(rec.catalog, int(ev.item_idx))
            t_blocked, t_reason = blocklist.is_track_blocked(
                catalog=rec.catalog,
                track_idx=ev.item_idx,
                artist_id=ev_artist_id,
                artist=ev.artist,
                title=ev.title,
                rec_mbid=ev.rec_mbid,
                art_mbid=ev.art_mbid,
                track_id=ev.track_id,
                stem=ev.stem,
            )
            if not t_blocked and getattr(ev, "extra_art_mbids", ()):
                for extra_mb in ev.extra_art_mbids:
                    t_blocked, t_reason = blocklist.is_track_blocked(art_mbid=extra_mb)
                    if t_blocked:
                        break
            if t_blocked:
                rejected_events[t_reason] += 1
                continue
            clean_evs.append(ev)

        if len(clean_evs) < (pc.min_history_len + pc.n_targets):
            rejected_users["too_few_clean_events"] += 1
            continue

        rng = np.random.default_rng(_deterministic_user_seed(pc.seed, rec.source_name, rec.user_key))

        # Establish strict temporal ordering
        if rec.has_real_timestamps and all(ev.timestamp is not None for ev in clean_evs):
            # Stable chronological sort
            ordered = sorted(clean_evs, key=lambda e: float(e.timestamp or 0.0))
            timestamps = np.asarray([float(e.timestamp or 0.0) for e in ordered], dtype=np.float64)
        else:
            perm = rng.permutation(len(clean_evs))
            ordered = [clean_evs[int(i)] for i in perm]
            # Synthetic monotonic timeline (avg ~4 min/track + occasional session gaps)
            gaps = rng.exponential(scale=240.0, size=len(ordered))
            sess_jumps = (rng.random(len(ordered)) < 0.12) * rng.uniform(3600.0, 86400.0, size=len(ordered))
            timestamps = np.cumsum(gaps + sess_jumps)

        # Infer session boundaries
        deltas = np.zeros(len(ordered), dtype=np.float64)
        if len(ordered) > 1:
            deltas[1:] = np.maximum(0.0, np.diff(timestamps))
        sess_bounds = np.zeros(len(ordered), dtype=np.uint8)
        sess_bounds[0] = 1
        sess_bounds[1:] = (deltas[1:] >= float(pc.session_gap_sec)).astype(np.uint8)

        # Causal split between history and held-out future targets
        if pc.split_mode == "next_session" and int(sess_bounds.sum()) >= 2:
            last_sess_start = int(np.flatnonzero(sess_bounds)[-1])
            if last_sess_start >= pc.min_history_len:
                cut = last_sess_start
            else:
                cut = len(ordered) - pc.n_targets
        else:
            cut = len(ordered) - pc.n_targets

        if cut < pc.min_history_len or cut >= len(ordered):
            rejected_users["invalid_causal_cut"] += 1
            continue

        # Assert finite timestamps & strict causal temporal invariant: max(hist_ts) <= min(target_ts)
        if not np.all(np.isfinite(timestamps)):
            raise ZeroLeakagePackError(
                f"Non-finite timestamp detected for user {rec.user_key}; refusing causal check bypass."
            )
        if float(timestamps[cut - 1]) > float(timestamps[cut]):
            raise ZeroLeakagePackError(
                f"Causal temporal violation for user {rec.user_key}: "
                f"hist_max_ts={timestamps[cut - 1]} > target_min_ts={timestamps[cut]}"
            )

        hist_evs = ordered[max(0, cut - pc.max_history_len) : cut]
        hist_ts = timestamps[max(0, cut - pc.max_history_len) : cut]
        hist_dt = deltas[max(0, cut - pc.max_history_len) : cut]
        hist_sb = sess_bounds[max(0, cut - pc.max_history_len) : cut]
        tgt_evs = ordered[cut:]
        pred_ts = float(timestamps[cut])

        hist_items: list[int] = []
        hist_comp: list[float] = []
        hist_plays: list[float] = []
        hist_rec: list[float] = []
        hist_dprev: list[float] = []
        hist_sess: list[int] = []
        hist_synth: list[int] = []

        for ev, ts_i, dt_i, sb_i in zip(hist_evs, hist_ts, hist_dt, hist_sb):
            if ev.completion_ratio is not None:
                comp = float(np.clip(ev.completion_ratio, 0.0, 1.0))
                if comp < pc.skip_threshold:
                    total_real_skips += 1
            else:
                # Play-count-derived positive completion prior for count-only CSR sources
                comp = float(np.clip(0.68 + 0.12 * np.log1p(max(ev.play_count, 1.0)), 0.70, 1.0))

            hist_items.append(int(ev.item_idx))
            hist_comp.append(comp)
            hist_plays.append(float(max(ev.play_count, 1.0)))
            hist_rec.append(float(max(0.0, pred_ts - float(ts_i))))
            hist_dprev.append(float(max(0.0, float(dt_i))))
            hist_sess.append(int(sb_i))
            hist_synth.append(0)
            _record_packed_event_audit(rec.catalog, ev)

        # Optional explicitly-tagged synthetic skip injection (strictly avoiding blocked tracks & artists).
        # Interleave synthetic skips strictly BEFORE the tail real history event (never appended to the
        # session tail) with chronologically consistent timestamps so session recency/boundaries stay coherent.
        if pc.synthetic_skip_rate > 0.0 and len(hist_items) > 0:
            cat_art_arr = cat_art_arrays.get(rec.catalog)
            cat_n_items = int(len(cat_art_arr)) if cat_art_arr is not None else int(pc.n_catalog_items)
        else:
            cat_n_items = 0
        if pc.synthetic_skip_rate > 0.0 and cat_n_items > 0 and len(hist_items) > 0:
            n_synth = max(1, int(round(len(hist_items) * pc.synthetic_skip_rate)))
            n_synth = min(n_synth, max(0, pc.max_history_len - len(hist_items)))
            user_pos_set = set(hist_items) | {int(e.item_idx) for e in tgt_evs}
            cat_blocked_tracks = blocklist.blocked_track_indices.get(rec.catalog, set())
            cat_blocked_arts = blocklist.blocked_artist_ids.get(rec.catalog, set())
            hist_entries: list[tuple[float, int, float, float, int]] = [
                (float(ts_i), it, comp_i, pl_i, sy_i)
                for ts_i, it, comp_i, pl_i, sy_i in zip(hist_ts, hist_items, hist_comp, hist_plays, hist_synth)
            ]
            injected_any = False
            for _ in range(n_synth):
                for _attempt in range(32):
                    cand = int(rng.integers(0, cat_n_items))
                    if cand in user_pos_set or cand in cat_blocked_tracks:
                        continue
                    cand_art_id = _lookup_artist_id(rec.catalog, cand)
                    if cand_art_id is not None and cand_art_id in cat_blocked_arts:
                        continue
                    # Fail-closed when blocked_artist_ids exist for this catalog and artist mapping is unknown
                    if cat_blocked_arts and cand_art_id is None:
                        continue
                    # Insert strictly before the final real history event so synthetic skips never sit
                    # at the session tail, while preserving 100% of original real session boundaries.
                    sess_gap = float(pc.session_gap_sec)
                    if len(hist_entries) >= 2:
                        ins_pos = int(rng.integers(1, len(hist_entries)))
                        t_lo = hist_entries[ins_pos - 1][0]
                        t_hi = hist_entries[ins_pos][0]
                        gap = t_hi - t_lo
                        if gap >= sess_gap:
                            # Keep t_hi - synth_ts >= sess_gap (preserving the real boundary at t_hi)
                            # and synth_ts - t_lo < sess_gap (avoiding a spurious extra boundary).
                            headroom = gap - sess_gap
                            if headroom > 1.0:
                                offset = float(rng.uniform(0.0, min(headroom * 0.5, sess_gap * 0.25)))
                                synth_ts = t_lo + offset
                            else:
                                synth_ts = t_lo
                        elif gap > 0.0:
                            synth_ts = float(rng.uniform(t_lo, t_hi))
                        else:
                            synth_ts = t_lo
                    else:
                        ins_pos = 0
                        t_hi = hist_entries[0][0]
                        if t_hi >= sess_gap + 10.0:
                            synth_ts = max(0.0, t_hi - sess_gap - float(rng.uniform(10.0, 120.0)))
                        else:
                            synth_ts = max(0.0, t_hi - float(rng.uniform(10.0, 120.0)))
                    synth_comp = float(rng.uniform(0.02, max(0.03, pc.skip_threshold - 0.03)))
                    hist_entries.insert(ins_pos, (synth_ts, cand, synth_comp, 1.0, 1))
                    user_pos_set.add(cand)
                    seen_items_by_catalog[rec.catalog].add(cand)
                    if cand_art_id is not None:
                        seen_artist_ids_by_catalog[rec.catalog].add(cand_art_id)
                    total_synth_skips += 1
                    injected_any = True
                    break
            if injected_any:
                hist_items = [e[1] for e in hist_entries]
                hist_comp = [e[2] for e in hist_entries]
                hist_plays = [e[3] for e in hist_entries]
                hist_synth = [e[4] for e in hist_entries]
                new_ts = [e[0] for e in hist_entries]
                hist_rec = [float(max(0.0, pred_ts - ts_i)) for ts_i in new_ts]
                hist_dprev = [0.0] + [
                    float(max(0.0, new_ts[i] - new_ts[i - 1])) for i in range(1, len(new_ts))
                ]
                hist_sess = [1] + [
                    1 if hist_dprev[i] >= float(pc.session_gap_sec) else 0
                    for i in range(1, len(new_ts))
                ]

        tgt_items: list[int] = []
        tgt_comp: list[float] = []
        for ev in tgt_evs:
            tgt_items.append(int(ev.item_idx))
            comp = (
                float(np.clip(ev.completion_ratio, 0.0, 1.0))
                if ev.completion_ratio is not None
                else float(np.clip(0.68 + 0.12 * np.log1p(max(ev.play_count, 1.0)), 0.70, 1.0))
            )
            tgt_comp.append(comp)
            _record_packed_event_audit(rec.catalog, ev)

        split_id = _assign_user_split(pc.seed, rec.source_name, rec.user_key, pc.val_user_frac, pc.test_user_frac)
        src_id = SOURCE_NAME_TO_ID.get(rec.source_name, 0)
        cat_id = _get_catalog_id(rec.catalog)

        buf["hist_item_idx"].extend(hist_items)
        buf["hist_completion"].extend(hist_comp)
        buf["hist_play_count"].extend(hist_plays)
        buf["hist_recency_sec"].extend(hist_rec)
        buf["hist_delta_prev_sec"].extend(hist_dprev)
        buf["hist_session_boundary"].extend(hist_sess)
        buf["hist_is_synthetic_skip"].extend(hist_synth)
        buf["target_item_idx"].extend(tgt_items)
        buf["target_completion"].extend(tgt_comp)
        buf["user_ptr"].append(len(buf["hist_item_idx"]))
        buf["target_ptr"].append(len(buf["target_item_idx"]))
        buf["user_split"].append(split_id)
        buf["user_source"].append(src_id)
        buf["user_catalog"].append(cat_id)
        buf["user_has_real_ts"].append(1 if rec.has_real_timestamps else 0)

        seen_users_packed.add(normalize_text(rec.user_key))
        if rec.orig_user_id is not None:
            seen_orig_ids_packed.add(int(rec.orig_user_id))
        if rec.mpd_pid is not None:
            seen_mpd_pids_packed.add(int(rec.mpd_pid))
        if rec.mpd_slice is not None:
            seen_mpd_slices_packed.add(str(rec.mpd_slice))
        per_source_users[rec.source_name] += 1
        per_catalog_users[rec.catalog] += 1
        split_counts[split_id] += 1
        total_users += 1
        total_hist_events += len(hist_items)
        total_target_events += len(tgt_items)

        if len(buf["user_split"]) >= int(pc.shard_size_users):
            sd = shards_root / f"shard_{len(shard_metas):04d}"
            shard_metas.append(_flush_shard(sd, buf))
            buf = _new_shard_buffer()

    if buf["user_split"]:
        sd = shards_root / f"shard_{len(shard_metas):04d}"
        shard_metas.append(_flush_shard(sd, buf))

    # Post-pack independent zero-leakage verification pass across all user/track/artist/MBID/slice keys
    overlap_mpd_slices = len(seen_mpd_slices_packed & blocklist.blocked_mpd_slices)
    overlap_users = (
        len(seen_users_packed & blocklist.blocked_usernames)
        + len(seen_orig_ids_packed & blocklist.blocked_orig_user_ids)
        + len(seen_mpd_pids_packed & blocklist.blocked_mpd_pids)
        + overlap_mpd_slices
    )
    overlap_track_idx = sum(
        len(items & blocklist.blocked_track_indices.get(cat, set()))
        for cat, items in seen_items_by_catalog.items()
    )
    overlap_artist_ids = sum(
        len(arts & blocklist.blocked_artist_ids.get(cat, set()))
        for cat, arts in seen_artist_ids_by_catalog.items()
    )
    overlap_artists_norm = len(seen_artists_norm & blocklist.blocked_artists_norm)
    overlap_artists_collapsed = len(seen_artists_collapsed & blocklist.blocked_artists_collapsed)
    overlap_artist_titles = (
        len(seen_artist_titles_norm & blocklist.blocked_artist_titles_norm)
        + len(seen_artist_titles_collapsed & blocklist.blocked_artist_titles_collapsed)
    )
    overlap_mbids = (
        len(seen_rec_mbids & blocklist.blocked_rec_mbids)
        + len(seen_art_mbids & blocklist.blocked_art_mbids)
    )
    overlap_track_ids = len(seen_track_ids & blocklist.blocked_track_ids)
    overlap_tracks = (
        overlap_track_idx
        + overlap_track_ids
        + overlap_artist_ids
        + overlap_artists_norm
        + overlap_artists_collapsed
        + overlap_artist_titles
        + overlap_mbids
    )
    if pc.strict_zero_leakage and (overlap_users > 0 or overlap_tracks > 0):
        raise ZeroLeakagePackError(
            f"Post-pack zero-leakage audit FAILED: overlap_eval_users={overlap_users}, "
            f"overlap_eval_tracks={overlap_tracks} "
            f"(track_idx={overlap_track_idx}, track_ids={overlap_track_ids}, artist_ids={overlap_artist_ids}, "
            f"artists_norm={overlap_artists_norm}, artists_collapsed={overlap_artists_collapsed}, "
            f"artist_titles={overlap_artist_titles}, mbids={overlap_mbids}, mpd_slices={overlap_mpd_slices})"
        )

    # Persist exact blocked catalog track indices strictly scoped to active packed catalog(s)
    # so downstream negative sampling never touches eval tracks or leaks across catalog namespaces.
    active_cats = set(seen_items_by_catalog) | set(cat_art_arrays) | set(per_catalog_users)
    active_cats_sorted = sorted(active_cats)
    active_cat_map = {c: _get_catalog_id(c) for c in active_cats_sorted}
    n_cat_limit_default = int(pc.n_catalog_items)
    blocked_by_catalog: dict[str, list[int]] = {}
    for cat_name in active_cats_sorted:
        art_arr = cat_art_arrays.get(cat_name)
        n_cat_limit = int(len(art_arr)) if art_arr is not None else n_cat_limit_default
        cat_blocked: set[int] = set()
        for raw_idx in blocklist.blocked_track_indices.get(cat_name, set()):
            ii = int(raw_idx)
            if n_cat_limit <= 0 or 0 <= ii < n_cat_limit:
                cat_blocked.add(ii)
        cat_ba = blocklist.blocked_artist_ids.get(cat_name, set())
        if art_arr is not None and cat_ba:
            for ti, aid in enumerate(art_arr.tolist()):
                if int(aid) in cat_ba and (n_cat_limit <= 0 or 0 <= int(ti) < n_cat_limit):
                    cat_blocked.add(int(ti))
        blocked_by_catalog[cat_name] = sorted(cat_blocked)

    is_multi_catalog = len(active_cats_sorted) > 1
    # Never flatten colliding per-catalog indices into one un-namespaced list when multiple catalogs are packed
    flat_blocked_indices: list[int] = (
        sorted({i for idxs in blocked_by_catalog.values() for i in idxs}) if not is_multi_catalog else []
    )

    manifest = {
        "schema_version": "taste_xfmr_shards_v1",
        "config": asdict(pc),
        "active_catalogs": active_cats_sorted,
        "multi_catalog": is_multi_catalog,
        "catalog_name_to_id": active_cat_map,
        "catalog_id_to_name": {str(v): k for k, v in active_cat_map.items()},
        "blocked_catalog_track_indices": flat_blocked_indices,
        "blocked_catalog_track_indices_by_catalog": blocked_by_catalog,
        "section_contract": {
            "temporal_k": int(pc.temporal_k),
            "section_span_mode": str(pc.section_span_mode),
            "causal_heard_section_mask_valid": (pc.section_span_mode == "full_track_chronological"),
            "contract": (
                "K chronological sections span [0%, 100%] of each track (or clip relative to "
                "completion_ratio); required when TasteXfmrConfig.causal_heard_section_mask=True."
            ),
        },
        "counts": {
            "total_users": total_users,
            "train_users": int(split_counts[SPLIT_TRAIN]),
            "val_users": int(split_counts[SPLIT_VAL]),
            "test_users": int(split_counts[SPLIT_TEST]),
            "total_hist_events": total_hist_events,
            "total_target_events": total_target_events,
            "total_real_skips": total_real_skips,
            "total_synthetic_skips": total_synth_skips,
            "per_source_users": dict(per_source_users),
            "per_catalog_users": dict(per_catalog_users),
            "unique_items_by_catalog": {c: len(items) for c, items in sorted(seen_items_by_catalog.items())},
        },
        "catalog_manifest_audit": dict(catalog_manifest_audit) if catalog_manifest_audit is not None else None,
        "leakage_audit": {
            "zero_overlap_verified": (overlap_users == 0 and overlap_tracks == 0),
            "overlap_eval_users": overlap_users,
            "overlap_eval_tracks": overlap_tracks,
            "overlap_breakdown": {
                "mpd_slices": overlap_mpd_slices,
                "track_indices": overlap_track_idx,
                "track_ids": overlap_track_ids,
                "artist_ids": overlap_artist_ids,
                "artists_norm": overlap_artists_norm,
                "artists_collapsed": overlap_artists_collapsed,
                "artist_titles": overlap_artist_titles,
                "mbids": overlap_mbids,
            },
            "rejected_users_by_reason": dict(rejected_users),
            "rejected_events_by_reason": dict(rejected_events),
            "blocklist_fingerprint": blocklist.audit_fingerprint(),
        },
        "shards": shard_metas,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class MemmapSequenceShardReader:
    """Zero-copy `np.load(..., mmap_mode='r')` reader over packed user sequence shards."""

    def __init__(self, shard_dir: str | Path):
        self.shard_dir = Path(shard_dir)
        self.user_ptr = np.load(self.shard_dir / "user_ptr.npy", mmap_mode="r")
        self.target_ptr = np.load(self.shard_dir / "target_ptr.npy", mmap_mode="r")
        self.user_split = np.load(self.shard_dir / "user_split.npy", mmap_mode="r")
        self.user_source = np.load(self.shard_dir / "user_source.npy", mmap_mode="r")
        cat_path = self.shard_dir / "user_catalog.npy"
        self.user_catalog = np.load(cat_path, mmap_mode="r") if cat_path.is_file() else None
        self.user_has_real_ts = np.load(self.shard_dir / "user_has_real_ts.npy", mmap_mode="r")
        self.hist_item_idx = np.load(self.shard_dir / "hist_item_idx.npy", mmap_mode="r")
        self.hist_completion = np.load(self.shard_dir / "hist_completion.npy", mmap_mode="r")
        self.hist_play_count = np.load(self.shard_dir / "hist_play_count.npy", mmap_mode="r")
        self.hist_recency_sec = np.load(self.shard_dir / "hist_recency_sec.npy", mmap_mode="r")
        self.hist_delta_prev_sec = np.load(self.shard_dir / "hist_delta_prev_sec.npy", mmap_mode="r")
        self.hist_session_boundary = np.load(self.shard_dir / "hist_session_boundary.npy", mmap_mode="r")
        self.hist_is_synthetic_skip = np.load(self.shard_dir / "hist_is_synthetic_skip.npy", mmap_mode="r")
        self.target_item_idx = np.load(self.shard_dir / "target_item_idx.npy", mmap_mode="r")
        self.target_completion = np.load(self.shard_dir / "target_completion.npy", mmap_mode="r")

    def __len__(self) -> int:
        return int(len(self.user_split))

    def get_user(self, idx: int) -> dict[str, Any]:
        hs, he = int(self.user_ptr[idx]), int(self.user_ptr[idx + 1])
        ts, te = int(self.target_ptr[idx]), int(self.target_ptr[idx + 1])
        return {
            "split": int(self.user_split[idx]),
            "source_id": int(self.user_source[idx]),
            "catalog_id": int(self.user_catalog[idx]) if self.user_catalog is not None else 0,
            "has_real_ts": bool(self.user_has_real_ts[idx]),
            "hist_item_idx": np.asarray(self.hist_item_idx[hs:he], dtype=np.int32),
            "hist_completion": np.asarray(self.hist_completion[hs:he], dtype=np.float32),
            "hist_play_count": np.asarray(self.hist_play_count[hs:he], dtype=np.float32),
            "hist_recency_sec": np.asarray(self.hist_recency_sec[hs:he], dtype=np.float32),
            "hist_delta_prev_sec": np.asarray(self.hist_delta_prev_sec[hs:he], dtype=np.float32),
            "hist_session_boundary": np.asarray(self.hist_session_boundary[hs:he], dtype=np.uint8),
            "hist_is_synthetic_skip": np.asarray(self.hist_is_synthetic_skip[hs:he], dtype=np.uint8),
            "target_item_idx": np.asarray(self.target_item_idx[ts:te], dtype=np.int32),
            "target_completion": np.asarray(self.target_completion[ts:te], dtype=np.float32),
        }
