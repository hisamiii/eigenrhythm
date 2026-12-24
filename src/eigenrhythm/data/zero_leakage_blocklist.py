"""Unified, deterministic Zero-Leakage Blocklist for Multi-Source Taste Graph Expansion (Wave 0.3).

Single source of truth reusing `eigenrhythm.textnorm`, `eigenrhythm.harvest.leakage_gate`, and
`eigenrhythm.taste_xfmr.data_packer`. Scrubs and audits ALL eval leakage vectors across:
  - `bench_p6` (`data/bench_p6/corpus.sqlite`, read-only `?mode=ro`)
  - `ug1k` (`data/bench_underground_1k/corpus.sqlite`, read-only `?mode=ro`)
  - Personal library (`data/library.db`, read-only `?mode=ro`)
  - Sealed `final_test` (`lb_wide_v231_artist_disjoint_s2026` reconstructed without evaluation)
    (wording note per nekomata s2026 ruling 2026-12-23: the config name is a proper noun and
    stays; 'artist_disjoint' for s2026 means OLD-ID-space (wave34 manifest space) disjointness,
    verified 0 direct exposure -- NOT canonical-union-find disjointness; measured canonical-group
    overlap exists and is an upper bound only, token-merge inflated)
  - Sealed Spotify MPD eval (`3,000` PIDs from `sealed_mpd_split.npz` + sealed slices)

Enforces strict `0` overlap across all 7 ID fields + usernames + sealed MPD PIDs:
  1. `deezer_track_id`
  2. `deezer_artist_id`
  3. `recording_mbid`
  4. `artist_mbid`
  5. `art_norm`
  6. `art_coll`
  7. `art_title_norm` (and `art_title_coll`)
  + `usernames` (raw + normalized + `final_test` hashes)
  + `sealed_mpd_pids` (+ sealed MPD slice filenames)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eigenrhythm.bench.academic_suite import DISJOINT_MPD_SLICES_100
from eigenrhythm.bench.id_validation import (
    validate_integer_id_scalar,
    validate_integer_ids,
)
from eigenrhythm.harvest.leakage_gate import (
    ZeroLeakageViolationError,
    strip_ensemble_suffixes,
)
from eigenrhythm.taste_xfmr.data_packer import (
    ZeroLeakageBlocklist as _BaseZeroLeakageBlocklist,
    collapse_artist_text,
    extract_artist_keys,
    normalize_artist,
    normalize_text,
    normalize_title,
)

AUDIT_ID_FIELDS: tuple[str, ...] = (
    "deezer_track_id",
    "deezer_artist_id",
    "itunes_track_id",
    "itunes_artist_id",
    "recording_mbid",
    "artist_mbid",
    "art_norm",
    "art_coll",
    "art_title_norm",
    "art_title_coll",
)

# MusicBrainz Special Purpose Artist (SPA) MBIDs (Audit #4 P0-5):
# Never allow placeholder artist MBIDs to enter `blocked_artist_mbids` and falsely block unrelated artists.
MB_SPECIAL_PURPOSE_ARTIST_MBIDS: frozenset[str] = frozenset(
    {
        "125ec42a-7229-4250-afc5-e057484327fe",  # [unknown]
        "89ad4ac3-39f7-470e-963a-56509c546377",  # Various Artists
        "f731ccc4-e22a-43af-a747-64213329e088",  # [anonymous]
        "eec63d3c-3b81-4ad4-b1e4-7c147d4d2b61",  # [no artist]
    }
)

SEED_S2026 = 2026


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only (`?mode=ro`)."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _sha256_sorted(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(set(items)):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _clean_id(val: Any, *, lower: bool = False) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if not s or s.lower() == "none":
        return ""
    return s.lower() if lower else s


def canonical_catalog_meta(rec: Mapping[str, Any]) -> dict[str, str]:
    """Extract canonical 7-field audit metadata from a track/manifest record."""
    artist_raw = str(rec.get("norm_artist") or rec.get("artist_raw") or rec.get("artist") or "")
    title_raw = str(rec.get("norm_title") or rec.get("title_raw") or rec.get("title") or "")
    a_s = normalize_artist(artist_raw)
    t_s = normalize_title(title_raw)
    ac = collapse_artist_text(a_s) if a_s else ""
    tc = collapse_artist_text(t_s) if t_s else ""

    dz_tid = _clean_id(rec.get("deezer_track_id"))
    if not dz_tid:
        tid = _clean_id(rec.get("track_id"), lower=True)
        stem = _clean_id(rec.get("stem"), lower=True)
        if tid.startswith("deezer:"):
            dz_tid = tid.split(":", 1)[1].strip()
        elif stem.startswith("dz_"):
            dz_tid = stem[3:].strip()

    it_tid = _clean_id(rec.get("itunes_track_id"))
    if not it_tid:
        for raw_k in (rec.get("track_id"), rec.get("candidate_id"), rec.get("stem")):
            sk = _clean_id(raw_k, lower=True)
            if sk.startswith("itunes_preview:"):
                it_tid = sk.split(":", 1)[1].strip()
                break
            if sk.startswith("itunes:"):
                it_tid = sk.split(":", 1)[1].strip()
                break
            if sk.startswith("it_"):
                it_tid = sk[3:].strip()
                break

    return {
        "deezer_track_id": dz_tid,
        "deezer_artist_id": _clean_id(rec.get("deezer_artist_id")),
        "itunes_track_id": it_tid,
        "itunes_artist_id": _clean_id(rec.get("itunes_artist_id")),
        "recording_mbid": _clean_id(rec.get("recording_mbid") or rec.get("rec_mbid"), lower=True),
        "artist_mbid": _clean_id(rec.get("artist_mbid") or rec.get("art_mbid"), lower=True),
        "art_norm": a_s,
        "art_coll": ac,
        "art_title_norm": f"{a_s}||{t_s}" if (a_s and t_s) else "",
        "art_title_coll": f"{ac}||{tc}" if (ac and tc) else "",
    }


def _load_sqlite_eval_suite_meta(db_path: Path) -> dict[str, set[str]]:
    """Read-only (`?mode=ro`) extraction of all eval usernames and 7-field track/artist IDs."""
    if not db_path.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED: required eval corpus SQLite missing: {db_path}")
    con = _open_sqlite_ro(db_path)
    users_raw: set[str] = set()
    users_norm: set[str] = set()
    fields: dict[str, set[str]] = {k: set() for k in AUDIT_ID_FIELDS}
    try:
        tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "users" not in tables or "catalog_tracks" not in tables:
            raise ValueError(
                f"FAIL-CLOSED: eval corpus SQLite {db_path} missing required tables "
                f"(found={sorted(tables)}, need=['catalog_tracks', 'users'])"
            )
        for (u,) in con.execute("SELECT user_name FROM users").fetchall():
            if u:
                s = str(u)
                users_raw.add(s)
                un = normalize_text(s)
                if un:
                    users_norm.add(un)
        cols = {
            r[1] for r in con.execute("PRAGMA table_info(catalog_tracks)").fetchall()
        }
        sel = [
            c
            for c in (
                "artist",
                "title",
                "norm_artist",
                "norm_title",
                "recording_mbid",
                "artist_mbid",
                "deezer_track_id",
                "deezer_artist_id",
            )
            if c in cols
        ]
        if not sel:
            raise ValueError(f"FAIL-CLOSED: catalog_tracks in {db_path} has no recognized ID columns")
        rows = con.execute(f"SELECT {', '.join(sel)} FROM catalog_tracks").fetchall()
        for row in rows:
            rec = dict(zip(sel, row, strict=True))
            meta = canonical_catalog_meta(rec)
            for k in AUDIT_ID_FIELDS:
                if meta[k]:
                    if k == "artist_mbid" and meta[k] in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
                        continue
                    fields[k].add(meta[k])
            # Also add split artist tokens & ensemble bases to art_norm / art_coll
            a_src = rec.get("artist") or rec.get("norm_artist") or ""
            t_src = rec.get("title") or rec.get("norm_title") or ""
            if a_src:
                nk_set, ck_set = extract_artist_keys(str(a_src), title=str(t_src))
                for nk in nk_set:
                    if nk:
                        fields["art_norm"].add(nk)
                        eb = strip_ensemble_suffixes(nk)
                        if eb:
                            fields["art_norm"].add(eb)
                for ck in ck_set:
                    if ck:
                        fields["art_coll"].add(ck)
    finally:
        con.close()
    if not users_raw or not users_norm:
        raise ValueError(f"FAIL-CLOSED: eval corpus SQLite {db_path} has empty users table")
    if not any(fields.values()):
        raise ValueError(f"FAIL-CLOSED: eval corpus SQLite {db_path} has empty catalog_tracks table")
    return {
        "users_raw": users_raw,
        "users_norm": users_norm,
        **fields,
    }


def reconstruct_s2026_artist_splits(
    taste_shards_dir: Path,
    wave34_manifest_path: Path,
    seed: int = SEED_S2026,
) -> dict[str, Any]:
    """Reconstruct exact `lb_wide_v231_artist_disjoint_s2026` artist/target ID sets without eval.

    Wording note (nekomata s2026 ruling 2026-12-23): the config name is a proper noun and
    stays; 'artist_disjoint' for s2026 denotes OLD-ID-space (wave34 manifest space)
    disjointness, verified 0 direct exposure -- never canonical-union-find disjointness;
    measured canonical-group overlap exists and is an upper bound only (token-merge
    inflated). The artist IDs reconstructed here are wave34 old-space IDs, which is why
    align_final_test_artist_ids_to_catalog must translate them before any comparison
    against current-catalog-space IDs.
    """
    t_m = json.loads((taste_shards_dir / "manifest.json").read_text(encoding="utf-8"))
    w34 = json.loads(wave34_manifest_path.read_text(encoding="utf-8"))
    orig_to_artist = {int(r["orig_idx"]): int(r["artist_id"]) for r in w34}

    t_idx_all: list[np.ndarray] = []
    for sm in t_m["shards"]:
        sd = taste_shards_dir / "shards" / sm["shard_name"]
        tp = np.load(sd / "target_ptr.npy").astype(np.int64)
        ti = np.load(sd / "target_item_idx.npy").astype(np.int64)
        t_idx_all.append(ti[tp[:-1]])
    t_idx = np.concatenate(t_idx_all)
    t_artist = np.array([orig_to_artist[int(t)] for t in t_idx], dtype=np.int64)

    uniq_artists = np.array(sorted(set(t_artist.tolist())), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(uniq_artists))
    n_val = int(round(len(uniq_artists) * 0.10))
    n_test = int(round(len(uniq_artists) * 0.10))
    val_artists = {int(a) for a in uniq_artists[perm[:n_val]].tolist()}
    test_artists = {int(a) for a in uniq_artists[perm[n_val : n_val + n_test]].tolist()}

    val_mask = np.isin(t_artist, list(val_artists))
    test_mask = np.isin(t_artist, list(test_artists))
    return {
        "n_total_users_s2026": int(len(t_idx)),
        "val_artists": val_artists,
        "test_artists": test_artists,
        "val_target_tracks": {int(x) for x in t_idx[val_mask].tolist()},
        "test_target_tracks": {int(x) for x in t_idx[test_mask].tolist()},
        "n_val_users_s2026": int(val_mask.sum()),
        "n_test_users_s2026": int(test_mask.sum()),
    }


@dataclass
class ZeroLeakageBlocklist:
    """Unified, fail-closed zero-leakage blocklist for multi-source taste expansion."""

    blocked_usernames_raw: set[str] = field(default_factory=set)
    blocked_usernames_norm: set[str] = field(default_factory=set)
    blocked_user_hashes: set[bytes] = field(default_factory=set)
    blocked_mpd_pids: set[int] = field(default_factory=set)
    blocked_mpd_slices: set[str] = field(default_factory=lambda: set(DISJOINT_MPD_SLICES_100))

    blocked_deezer_track_ids: set[str] = field(default_factory=set)
    blocked_deezer_artist_ids: set[str] = field(default_factory=set)
    blocked_itunes_track_ids: set[str] = field(default_factory=set)
    blocked_itunes_artist_ids: set[str] = field(default_factory=set)
    blocked_recording_mbids: set[str] = field(default_factory=set)
    blocked_artist_mbids: set[str] = field(default_factory=set)
    blocked_art_norm: set[str] = field(default_factory=set)
    blocked_art_coll: set[str] = field(default_factory=set)
    blocked_art_title_norm: set[str] = field(default_factory=set)
    blocked_art_title_coll: set[str] = field(default_factory=set)

    # Sealed final_test (s2026) artist/track IDs in the 141,782 catalog space
    final_test_artist_ids: set[int] = field(default_factory=set)
    final_test_track_indices: set[int] = field(default_factory=set)
    val_artist_ids: set[int] = field(default_factory=set)
    val_track_indices: set[int] = field(default_factory=set)

    # One-shot guard for `align_final_test_artist_ids_to_catalog`: set to True after a
    # successful in-place artist-ID space alignment. Any repeat alignment call on the same
    # blocklist fails closed, because re-translating already-current-space IDs through the
    # wave34 map can silently flip them under coincidental ID collisions.
    artist_id_space_aligned: bool = field(default=False, repr=False)

    # Per-suite meta for granular audit reporting
    suite_eval_meta: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    base_blocklist: _BaseZeroLeakageBlocklist | None = None
    loaded_sources: list[str] = field(default_factory=list)

    def _field_map(self) -> dict[str, set[str]]:
        return {
            "deezer_track_id": self.blocked_deezer_track_ids,
            "deezer_artist_id": self.blocked_deezer_artist_ids,
            "itunes_track_id": self.blocked_itunes_track_ids,
            "itunes_artist_id": self.blocked_itunes_artist_ids,
            "recording_mbid": self.blocked_recording_mbids,
            "artist_mbid": self.blocked_artist_mbids,
            "art_norm": self.blocked_art_norm,
            "art_coll": self.blocked_art_coll,
            "art_title_norm": self.blocked_art_title_norm,
            "art_title_coll": self.blocked_art_title_coll,
        }

    def add_blocked_user(
        self,
        *,
        username: str | None = None,
        user_hash: bytes | None = None,
        mpd_pid: int | None = None,
        mpd_slice: str | None = None,
    ) -> None:
        if username:
            s = str(username)
            self.blocked_usernames_raw.add(s)
            un = normalize_text(s)
            if un:
                self.blocked_usernames_norm.add(un)
        if user_hash is not None:
            self.blocked_user_hashes.add(bytes(user_hash))
        if mpd_pid is not None:
            self.blocked_mpd_pids.add(int(mpd_pid))
        if mpd_slice:
            s_slice = str(mpd_slice).strip()
            if s_slice:
                self.blocked_mpd_slices.add(s_slice)
                self.blocked_mpd_slices.add(Path(s_slice).name)

    def add_blocked_track_meta(self, meta: Mapping[str, Any]) -> None:
        cm = canonical_catalog_meta(meta)
        fmap = self._field_map()
        for k in AUDIT_ID_FIELDS:
            if cm[k]:
                if k == "artist_mbid" and cm[k] in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
                    continue
                fmap[k].add(cm[k])
        # Also expand artist tokens
        a_src = meta.get("artist") or meta.get("norm_artist") or meta.get("artist_raw") or ""
        t_src = meta.get("title") or meta.get("norm_title") or meta.get("title_raw") or ""
        if a_src:
            nk_set, ck_set = extract_artist_keys(str(a_src), title=str(t_src))
            self.blocked_art_norm.update(nk_set)
            self.blocked_art_coll.update(ck_set)
            for nk in nk_set:
                eb = strip_ensemble_suffixes(nk)
                if eb:
                    self.blocked_art_norm.add(eb)

    def is_user_blocked(
        self,
        *,
        username: str | None = None,
        user_hash: bytes | None = None,
        mpd_pid: int | None = None,
        mpd_slice: str | None = None,
    ) -> tuple[bool, str]:
        if username is not None:
            if str(username) in self.blocked_usernames_raw:
                return True, "blocked_username_raw"
            un = normalize_text(str(username))
            if un and un in self.blocked_usernames_norm:
                return True, "blocked_username_norm"
        if user_hash is not None and bytes(user_hash) in self.blocked_user_hashes:
            return True, "blocked_user_hash"
        if mpd_pid is not None and int(mpd_pid) in self.blocked_mpd_pids:
            return True, "blocked_mpd_pid"
        if mpd_slice is not None:
            ss = str(mpd_slice).strip()
            if ss in self.blocked_mpd_slices or Path(ss).name in self.blocked_mpd_slices:
                return True, "blocked_mpd_slice"
        return False, ""

    def is_track_blocked(
        self,
        *,
        track_idx: int | None = None,
        artist_id: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str]:
        if track_idx is not None and int(track_idx) in self.final_test_track_indices:
            return True, "final_test_track_idx"
        if artist_id is not None and int(artist_id) in self.final_test_artist_ids:
            return True, "final_test_artist_id"
        if meta is not None:
            cm = (
                meta
                if all(k in meta for k in AUDIT_ID_FIELDS)
                else canonical_catalog_meta(meta)
            )
            fmap = self._field_map()
            for k in AUDIT_ID_FIELDS:
                v = cm.get(k, "")
                if k == "artist_mbid" and v in MB_SPECIAL_PURPOSE_ARTIST_MBIDS:
                    continue
                if v and v in fmap[k]:
                    return True, f"blocked_{k}"
            # Also check ensemble suffix stripped artist
            a_norm = cm.get("art_norm", "")
            if a_norm:
                eb = strip_ensemble_suffixes(a_norm)
                if eb and eb in self.blocked_art_norm:
                    return True, "blocked_art_ensemble_base"
        return False, ""

    @classmethod
    def from_data_dir(
        cls,
        data_dir: str | Path,
        *,
        lb_dir: str | Path | None = None,
        require_sealed_mpd: bool = True,
        require_s2026_final_test: bool = False,
    ) -> "ZeroLeakageBlocklist":
        """Build the unified blocklist fail-closed from local read-only eval artifacts."""
        root = Path(data_dir)
        bl = cls()

        # 0. Fail-closed presence check for required eval blocklist artifacts
        required_files = [
            root / "library.db",
            root / "bench_p6/fast_pack_p6f.npz",
            root / "wave3_dataprep/wave3_blocklist.json",
            root / "wave4_expansion/wave4_blocklist.json",
        ]
        if require_sealed_mpd:
            required_files.extend(
                [
                    root / "academic_suite/spotify_mpd_sealed/sealed_mpd_split.npz",
                    root / "academic_suite/spotify_mpd_sealed/sealed_mpd_manifest.json",
                ]
            )
        missing_req = [str(p) for p in required_files if not p.is_file()]
        if missing_req:
            raise FileNotFoundError(
                f"FAIL-CLOSED: required eval blocklist artifact(s) missing: {missing_req}"
            )
        if require_s2026_final_test and lb_dir is None:
            raise FileNotFoundError(
                "FAIL-CLOSED: require_s2026_final_test=True requires non-None lb_dir"
            )

        # 1. Reuse existing base ZeroLeakageBlocklist (p6, ug1k, wave3/4 blocklists, library.db)
        base = _BaseZeroLeakageBlocklist.from_data_dir(
            root,
            block_p6_held_r6_tracks=True,
            block_ug1k_eval_tracks=True,
            block_ug1k_metadata=True,
            block_mtt_eval_tracks=True,
        )
        bl.base_blocklist = base
        bl.blocked_usernames_norm.update(base.blocked_usernames)
        bl.blocked_mpd_pids.update(base.blocked_mpd_pids)
        bl.blocked_mpd_slices.update(base.blocked_mpd_slices)
        bl.blocked_recording_mbids.update(base.blocked_rec_mbids)
        bl.blocked_artist_mbids.update(base.blocked_art_mbids)
        bl.blocked_artist_mbids.difference_update(MB_SPECIAL_PURPOSE_ARTIST_MBIDS)
        bl.blocked_art_norm.update(base.blocked_artists_norm)
        bl.blocked_art_coll.update(base.blocked_artists_collapsed)
        bl.blocked_deezer_artist_ids.update(getattr(base, "blocked_deezer_artist_ids", ()))
        bl.blocked_itunes_artist_ids.update(getattr(base, "blocked_itunes_artist_ids", ()))
        for tid in base.blocked_track_ids:
            s_tid = str(tid).strip().lower()
            if s_tid.startswith("deezer:"):
                num = s_tid.split(":", 1)[1].strip()
                if num:
                    bl.blocked_deezer_track_ids.add(num)
            elif s_tid.startswith("dz_"):
                num = s_tid[3:].strip()
                if num:
                    bl.blocked_deezer_track_ids.add(num)
            elif s_tid.startswith("itunes:"):
                num = s_tid.split(":", 1)[1].strip()
                if num:
                    bl.blocked_itunes_track_ids.add(num)
            elif s_tid.startswith("it_"):
                num = s_tid[3:].strip()
                if num:
                    bl.blocked_itunes_track_ids.add(num)
        for at in base.blocked_artist_titles_norm:
            bl.blocked_art_title_norm.add(at.replace("|||", "||"))
        for atc in base.blocked_artist_titles_collapsed:
            bl.blocked_art_title_coll.add(atc.replace("|||", "||"))
        bl.loaded_sources.extend(base.loaded_sources)

        # 2. Load bench_p6 and ug1k corpus.sqlite strictly read-only (?mode=ro)
        for suite_name, rel_db in (
            ("bench_p6", "bench_p6/corpus.sqlite"),
            ("ug1k", "bench_underground_1k/corpus.sqlite"),
        ):
            db_p = root / rel_db
            smeta = _load_sqlite_eval_suite_meta(db_p)
            bl.suite_eval_meta[suite_name] = smeta
            bl.blocked_usernames_raw.update(smeta["users_raw"])
            bl.blocked_usernames_norm.update(smeta["users_norm"])
            fmap = bl._field_map()
            for k in AUDIT_ID_FIELDS:
                fmap[k].update(smeta[k])
            bl.blocked_artist_mbids.difference_update(MB_SPECIAL_PURPOSE_ARTIST_MBIDS)
            bl.loaded_sources.append(f"sqlite_ro:{suite_name}")

        # 3. Load all 3,000 sealed Spotify MPD eval PIDs + sealed slices
        mpd_npz = root / "academic_suite/spotify_mpd_sealed/sealed_mpd_split.npz"
        mpd_man = root / "academic_suite/spotify_mpd_sealed/sealed_mpd_manifest.json"
        if mpd_npz.is_file():
            with np.load(mpd_npz, allow_pickle=False) as z:
                for k in ("tr_pids", "va_pids", "te_pids"):
                    if k in z:
                        bl.blocked_mpd_pids.update(int(x) for x in z[k].tolist())
            bl.loaded_sources.append("sealed_mpd_split.npz")
        elif require_sealed_mpd:
            raise FileNotFoundError(
                f"FAIL-CLOSED: sealed MPD split missing: {mpd_npz}"
            )
        if require_sealed_mpd and len(bl.blocked_mpd_pids) < 3000:
            raise ValueError(
                f"FAIL-CLOSED: expected >= 3000 sealed MPD eval PIDs, got {len(bl.blocked_mpd_pids)}"
            )
        if mpd_man.is_file():
            mm = json.loads(mpd_man.read_text(encoding="utf-8"))
            for sl in mm.get("slices_used", []) + mm.get("disjoint_slices", []):
                bl.add_blocked_user(mpd_slice=str(sl))
            bl.loaded_sources.append("sealed_mpd_manifest.json")
        elif require_sealed_mpd:
            raise FileNotFoundError(
                f"FAIL-CLOSED: sealed MPD manifest missing: {mpd_man}"
            )

        # 4. Reconstruct sealed final_test (s2026) artist/track split without evaluating
        if lb_dir is not None:
            lbd = Path(lb_dir)
            ts_dir = lbd / "taste_shards_100k_wide"
            w34_man = lbd / "stage2_wide_pairs/wave34_train_manifest.json"
            if (ts_dir / "manifest.json").is_file() and w34_man.is_file():
                s2026 = reconstruct_s2026_artist_splits(ts_dir, w34_man, seed=SEED_S2026)
                bl.final_test_artist_ids.update(s2026["test_artists"])
                bl.final_test_track_indices.update(s2026["test_target_tracks"])
                bl.val_artist_ids.update(s2026["val_artists"])
                bl.val_track_indices.update(s2026["val_target_tracks"])
                bl.loaded_sources.append("s2026_sealed_final_test_keys")
            elif require_s2026_final_test:
                raise FileNotFoundError(
                    f"FAIL-CLOSED: s2026 sealed final_test manifests missing under {lbd}"
                )

        return bl

    def blocklist_summary(self) -> dict[str, Any]:
        return {
            "n_blocked_usernames_raw": len(self.blocked_usernames_raw),
            "n_blocked_usernames_norm": len(self.blocked_usernames_norm),
            "n_blocked_user_hashes": len(self.blocked_user_hashes),
            "n_blocked_mpd_pids": len(self.blocked_mpd_pids),
            "n_blocked_mpd_slices": len(self.blocked_mpd_slices),
            "n_blocked_deezer_track_ids": len(self.blocked_deezer_track_ids),
            "n_blocked_deezer_artist_ids": len(self.blocked_deezer_artist_ids),
            "n_blocked_itunes_track_ids": len(self.blocked_itunes_track_ids),
            "n_blocked_itunes_artist_ids": len(self.blocked_itunes_artist_ids),
            "n_blocked_recording_mbids": len(self.blocked_recording_mbids),
            "n_blocked_artist_mbids": len(self.blocked_artist_mbids),
            "n_blocked_art_norm": len(self.blocked_art_norm),
            "n_blocked_art_coll": len(self.blocked_art_coll),
            "n_blocked_art_title_norm": len(self.blocked_art_title_norm),
            "n_blocked_art_title_coll": len(self.blocked_art_title_coll),
            "n_final_test_artist_ids": len(self.final_test_artist_ids),
            "n_final_test_track_indices": len(self.final_test_track_indices),
            "usernames_sha256": _sha256_sorted(self.blocked_usernames_norm),
            "mpd_pids_sha256": _sha256_sorted(str(p) for p in self.blocked_mpd_pids),
            "loaded_sources": list(self.loaded_sources),
        }

    def audit_packed_shards(
        self,
        *,
        kept_track_indices: Iterable[int],
        cat_meta_by_idx: Mapping[int, Mapping[str, str]],
        kept_artist_ids: Iterable[int] = (),
        kept_usernames: Iterable[str] = (),
        kept_user_hashes: Iterable[bytes] = (),
        kept_mpd_pids: Iterable[int] = (),
        kept_mpd_slices: Iterable[str] = (),
        raise_on_violation: bool = True,
    ) -> dict[str, Any]:
        """Audit packed output against ALL 7 ID fields + usernames + sealed MPD PIDs + final_test.

        Raises `ZeroLeakageViolationError` fail-closed if ANY overlap > 0 when `raise_on_violation=True`.
        """
        kept_tracks_set = {int(x) for x in kept_track_indices}
        kept_artists_set = {int(x) for x in kept_artist_ids}

        # Collect seen 7-field values across kept tracks
        seen_vals: dict[str, set[str]] = {k: set() for k in AUDIT_ID_FIELDS}
        for idx in kept_tracks_set:
            m = cat_meta_by_idx.get(idx)
            if not m:
                continue
            for k in AUDIT_ID_FIELDS:
                v = m.get(k, "")
                if v:
                    seen_vals[k].add(v)

        fmap = self._field_map()
        global_field_hits: dict[str, int] = {
            k: len(seen_vals[k] & fmap[k]) for k in AUDIT_ID_FIELDS
        }

        per_suite_hits: dict[str, dict[str, int]] = {}
        for suite_name, smeta in self.suite_eval_meta.items():
            per_suite_hits[suite_name] = {
                k: len(seen_vals[k] & smeta[k]) for k in AUDIT_ID_FIELDS
            }

        # Usernames / hashes / MPD PIDs / MPD slices
        kept_u_raw = {str(u) for u in kept_usernames if u}
        kept_u_norm = {normalize_text(u) for u in kept_u_raw if normalize_text(u)}
        user_raw_hits = len(kept_u_raw & self.blocked_usernames_raw)
        user_norm_hits = len(kept_u_norm & self.blocked_usernames_norm)
        user_hash_hits = len({bytes(h) for h in kept_user_hashes} & self.blocked_user_hashes)
        mpd_pid_hits = len({int(p) for p in kept_mpd_pids} & self.blocked_mpd_pids)
        mpd_slice_hits = sum(
            1
            for s in set(kept_mpd_slices)
            if str(s) in self.blocked_mpd_slices or Path(str(s)).name in self.blocked_mpd_slices
        )

        ft_track_hits = len(kept_tracks_set & self.final_test_track_indices)
        ft_artist_hits = len(kept_artists_set & self.final_test_artist_ids)

        total_violations = (
            sum(global_field_hits.values())
            + user_raw_hits
            + user_norm_hits
            + user_hash_hits
            + mpd_pid_hits
            + mpd_slice_hits
            + ft_track_hits
            + ft_artist_hits
        )

        report = {
            "zero_overlap_verified": total_violations == 0,
            "total_violations": int(total_violations),
            "global_id_field_overlaps": global_field_hits,
            "per_suite_id_field_overlaps": per_suite_hits,
            "username_raw_overlaps": int(user_raw_hits),
            "username_norm_overlaps": int(user_norm_hits),
            "user_hash_overlaps": int(user_hash_hits),
            "sealed_mpd_pid_overlaps": int(mpd_pid_hits),
            "sealed_mpd_slice_overlaps": int(mpd_slice_hits),
            "final_test_track_overlaps": int(ft_track_hits),
            "final_test_artist_overlaps": int(ft_artist_hits),
            "n_kept_tracks_audited": len(kept_tracks_set),
            "n_kept_artists_audited": len(kept_artists_set),
            "blocklist_summary": self.blocklist_summary(),
        }

        if raise_on_violation and total_violations > 0:
            raise ZeroLeakageViolationError(
                f"FAIL-CLOSED ZERO-LEAKAGE VIOLATION ({total_violations} overlaps): "
                f"fields={global_field_hits}, users_raw={user_raw_hits}, "
                f"users_norm={user_norm_hits}, user_hashes={user_hash_hits}, "
                f"mpd_pids={mpd_pid_hits}, mpd_slices={mpd_slice_hits}, "
                f"ft_tracks={ft_track_hits}, ft_artists={ft_artist_hits}"
            )
        return report


def align_final_test_artist_ids_to_catalog(
    blocklist: ZeroLeakageBlocklist,
    catalog_artist_ids: np.ndarray,
    *,
    wave34_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Align wave34-space `final_test_artist_ids` / `val_artist_ids` to current `CatalogManifestIndex` space.

    w2_audit_er_17 CRITICAL fix (wave-7 p0-1): `reconstruct_s2026_artist_splits` emits artist IDs
    in the wave34 manifest space (max ~39,579), whereas `CatalogManifestIndex.from_manifests` builds
    current-space artist IDs (max ~38,501). Comparisons across these two spaces pass vacuously.
    Translates old-space artist IDs via shared `orig_idx` track alignment plus direct
    `final_test_track_indices` lookup.

    Fails closed on ALL of:
      - repeat call on an already-aligned blocklist (one-shot guard)
      - non-integer IDs: only genuine python/numpy integers are accepted, bools and
        fractional floats are rejected BEFORE any int() conversion (catalog array dtype,
        wave34 orig_idx/artist_id, final_test/val artist IDs, final_test/val track indices).
        All integer coercion is delegated to the shared fail-closed validators in
        eigenrhythm.bench.id_validation (single source of truth); this helper calls them
        with negative_policy="defer" and performs every domain-specific negative/range
        check itself, in this function, keeping the message families and error
        precedence pinned by tests/test_wave7_p0_1_artist_id_alignment.py
      - non-1-D catalog arrays (0-d scalars, 2-D+ matrices, generators): refused with a
        shape error BEFORE any coercion; the catalog must be a 1-D per-track array and
        is never flattened or reinterpreted as a track axis
      - negative artist IDs (catalog, wave34 manifest rows, final_test, val)
      - missing wave34 manifest when old-space IDs are present
      - any unmappable old-space artist ID
      - any out-of-range wave34 manifest row (orig_idx outside [0, n_tracks))
      - any out-of-range final_test/val track index
      - empty alignment from non-empty input
      - out-of-bounds aligned IDs
      - final_test OR val track-to-aligned coverage gaps

    ONE-SHOT: mutates `blocklist.final_test_artist_ids` and `blocklist.val_artist_ids` in place
    exactly once per blocklist and arms `blocklist.artist_id_space_aligned`. A repeat call on an
    already-aligned blocklist fails closed, because re-translating current-space IDs back through
    the wave34 map can silently flip them under coincidental ID collisions
    (e.g. old 0->current 1 and old 1->current 0 maps {0} -> {1} -> {0} on repeat calls).

    Artist IDs are indices, so they must be genuine python/numpy integers (bools and
    fractional floats are invalid) and >= 0 in every input: catalog `catalog_artist_ids`,
    wave34 manifest `orig_idx`/`artist_id` rows, and the blocklist's `final_test_artist_ids`
    / `val_artist_ids` / `final_test_track_indices` / `val_track_indices`. Valid numpy
    integer inputs (e.g. int32/int64 arrays and np.integer scalars) are preserved.
    """
    # FAIL-CLOSED one-shot guard: never re-align an already-aligned blocklist.
    if blocklist.artist_id_space_aligned:
        raise ValueError(
            "FAIL-CLOSED artist-ID alignment: align_final_test_artist_ids_to_catalog is ONE-SHOT; "
            "this blocklist was already aligned to catalog artist-ID space. Refusing repeat call: "
            "re-translating current-space IDs through the wave34 map can silently flip them under "
            "coincidental ID collisions. Build a fresh blocklist instead of re-aligning."
        )

    # FAIL-CLOSED: catalog artist IDs must be a genuine integer array (numpy integer
    # dtype or python ints). Fractional or bool values are rejected BEFORE any
    # conversion, because np.asarray(..., dtype=np.int64) would silently truncate them.
    # Coercion is delegated to the shared fail-closed validator (single source of
    # truth, eigenrhythm.bench.id_validation); the np.asarray pre-step keeps list /
    # object-dtype / ragged inputs behaving exactly as before. Negatives are DEFERRED
    # so the domain-specific negative check below keeps its own message family.
    raw_cat = np.asarray(catalog_artist_ids)
    # FAIL-CLOSED (nekomata snapshot-verification required fix): the catalog must be
    # a 1-D per-track array. Non-1-D input (0-d scalars, 2-D+ matrices, generators
    # that asarray turns into 0-d object arrays) is refused by the SHARED validator
    # below (eigenrhythm.bench.id_validation.validate_integer_ids rejects any ndarray
    # with ndim != 1 before any coercion), because a silently flattened 2-D catalog
    # would reinterpret every track index (n_tracks becomes n*m and artist ids get
    # remapped) -- the silent id-space reinterpretation class this helper exists to
    # prevent. All production call sites pass 1-D arrays
    # (CatalogManifestIndex.artist_ids, possibly .astype(np.int32)).
    cur_aids = validate_integer_ids(
        raw_cat,
        label="catalog artist IDs",
        require_integer_dtype=True,
        negative_policy="defer",
    )
    n_tracks = int(cur_aids.shape[0])
    # FAIL-CLOSED: catalog artist IDs are indices and must be >= 0. This is the
    # domain-specific negative check paired with the negative_policy="defer" catalog
    # call above (pinned by test_align_all_negative_cur_aids_fails_closed and
    # test_mutant_single_negative_catalog_aid_fails_closed).
    if n_tracks > 0 and int(cur_aids.min()) < 0:
        raise ValueError(
            "FAIL-CLOSED artist-ID alignment: negative catalog artist IDs are invalid "
            f"(indices must be >= 0; min={int(cur_aids.min())}, n_tracks={n_tracks})"
        )
    n_artists = int(cur_aids.max()) + 1 if n_tracks > 0 else 0

    # FAIL-CLOSED: blocklist IDs must be genuine integers (python int / numpy integer);
    # bools and fractional floats are rejected before any int() conversion by the shared
    # scalar validator. Negatives are DEFERRED here so the domain-specific negative
    # checks below keep their own message families and precedence.
    raw_ft = {
        validate_integer_id_scalar(a, label="final_test_artist_ids entry", negative_policy="defer")
        for a in blocklist.final_test_artist_ids
    }
    raw_val = {
        validate_integer_id_scalar(a, label="val_artist_ids entry", negative_policy="defer")
        for a in blocklist.val_artist_ids
    }
    raw_ft_tracks = {
        validate_integer_id_scalar(t, label="final_test_track_indices entry", negative_policy="defer")
        for t in blocklist.final_test_track_indices
    }
    raw_val_tracks = {
        validate_integer_id_scalar(t, label="val_track_indices entry", negative_policy="defer")
        for t in blocklist.val_track_indices
    }

    # FAIL-CLOSED: artist IDs are indices; negative final_test/val artist IDs are invalid.
    # Domain-specific negative checks paired with the defer calls above (pinned by
    # test_mutant_negative_final_test_artist_id_fails_closed /
    # test_mutant_negative_val_artist_id_fails_closed). Track-index negatives are
    # caught by the range check inside _translate_set below
    # (pinned by test_align_negative_track_index_fails_closed).
    neg_ft = sorted(a for a in raw_ft if a < 0)
    if neg_ft:
        raise ValueError(
            "FAIL-CLOSED artist-ID alignment: negative final_test artist IDs are invalid "
            f"(indices must be >= 0; sample={neg_ft[:5]})"
        )
    neg_val = sorted(a for a in raw_val if a < 0)
    if neg_val:
        raise ValueError(
            "FAIL-CLOSED artist-ID alignment: negative val artist IDs are invalid "
            f"(indices must be >= 0; sample={neg_val[:5]})"
        )

    old_to_cur: dict[int, set[int]] = {}
    manifest_available = wave34_manifest_path is not None and wave34_manifest_path.is_file()
    if manifest_available:
        w34_rows = json.loads(wave34_manifest_path.read_text(encoding="utf-8"))
        out_of_range_rows: list[tuple[int, int]] = []
        negative_artist_rows: list[tuple[int, int]] = []
        for row in w34_rows:
            # FAIL-CLOSED: wave34 orig_idx/artist_id must be genuine integers; bools and
            # fractional floats are rejected before any int() conversion by the shared
            # scalar validator. Negatives are DEFERRED so the domain-specific checks
            # below (negative artist_id rows, out-of-range orig_idx rows) keep their
            # own message families and precedence.
            t_idx = validate_integer_id_scalar(
                row["orig_idx"], label="wave34 manifest orig_idx", negative_policy="defer"
            )
            old_a = validate_integer_id_scalar(
                row["artist_id"], label="wave34 manifest artist_id", negative_policy="defer"
            )
            if old_a < 0:
                negative_artist_rows.append((t_idx, old_a))
            if 0 <= t_idx < n_tracks:
                old_to_cur.setdefault(old_a, set()).add(int(cur_aids[t_idx]))
            else:
                out_of_range_rows.append((t_idx, old_a))
        # FAIL-CLOSED: artist IDs are indices; negative wave34 artist_id rows are invalid.
        # Domain-specific negative check paired with the defer calls above (pinned by
        # test_mutant_negative_wave34_artist_id_fails_closed); raised before the
        # out-of-range orig_idx check below, preserving the existing precedence.
        if negative_artist_rows:
            sample = negative_artist_rows[:5]
            raise ValueError(
                f"FAIL-CLOSED artist-ID alignment: {len(negative_artist_rows)} wave34 manifest rows "
                f"have negative artist_id (indices must be >= 0; sample={sample})"
            )
        # FAIL-CLOSED: any out-of-range wave34 manifest row means partial coverage.
        # An old artist with some valid + some out-of-range rows would be silently
        # under-mapped, missing current-space artist IDs that should be blocked.
        # Domain-specific range check paired with the defer calls above; negative
        # orig_idx values land here too (pinned by test_align_negative_orig_idx_fails_closed
        # and test_align_out_of_range_orig_idx_fails_closed).
        if out_of_range_rows:
            sample = out_of_range_rows[:5]
            raise ValueError(
                f"FAIL-CLOSED artist-ID alignment: {len(out_of_range_rows)} wave34 manifest rows "
                f"have out-of-range orig_idx (sample={sample}), causing partial artist coverage"
            )

    # FAIL-CLOSED: old-space artist IDs exist but the wave34 manifest is missing -> cannot align.
    if (raw_ft or raw_val) and not manifest_available:
        raise ValueError(
            "FAIL-CLOSED artist-ID alignment: wave34 manifest missing but "
            f"final_test_artist_ids={len(raw_ft)} val_artist_ids={len(raw_val)} are in wave34 space"
        )

    # FAIL-CLOSED: every old-space artist ID must be mappable via the wave34 manifest.
    unmapped_ft = raw_ft - set(old_to_cur.keys())
    unmapped_val = raw_val - set(old_to_cur.keys())
    if unmapped_ft:
        raise ValueError(
            f"FAIL-CLOSED artist-ID alignment: {len(unmapped_ft)} old-space final_test artist IDs "
            f"unmappable via wave34 manifest (sample={sorted(unmapped_ft)[:5]})"
        )
    if unmapped_val:
        raise ValueError(
            f"FAIL-CLOSED artist-ID alignment: {len(unmapped_val)} old-space val artist IDs "
            f"unmappable via wave34 manifest (sample={sorted(unmapped_val)[:5]})"
        )

    def _translate_set(old_set: set[int], track_set: set[int], label: str) -> set[int]:
        out: set[int] = set()
        out_of_range_tracks: list[int] = []
        for t in track_set:
            ti = int(t)
            if 0 <= ti < n_tracks:
                out.add(int(cur_aids[ti]))
            else:
                out_of_range_tracks.append(ti)
        # FAIL-CLOSED: out-of-range track indices must raise, not be silently skipped.
        if out_of_range_tracks:
            raise ValueError(
                f"FAIL-CLOSED artist-ID alignment: {len(out_of_range_tracks)} {label} track indices "
                f"out of range [0, {n_tracks}) (sample={sorted(out_of_range_tracks)[:5]})"
            )
        for old_a in old_set:
            mapped = old_to_cur.get(int(old_a))
            if mapped:
                out.update(mapped)
        return out

    aligned_ft = _translate_set(raw_ft, raw_ft_tracks, "final_test")
    aligned_val = _translate_set(raw_val, raw_val_tracks, "val")

    if aligned_ft and max(aligned_ft) >= n_artists:
        raise ValueError(
            f"FAIL-CLOSED artist-ID space mismatch: max(aligned_final_test_artist_ids)={max(aligned_ft)} >= n_artists={n_artists}"
        )
    if aligned_val and max(aligned_val) >= n_artists:
        raise ValueError(
            f"FAIL-CLOSED artist-ID space mismatch: max(aligned_val_artist_ids)={max(aligned_val)} >= n_artists={n_artists}"
        )

    # FAIL-CLOSED: every in-range final_test track's current artist must be in aligned_ft.
    missing_ft = [
        int(t) for t in raw_ft_tracks
        if int(cur_aids[int(t)]) not in aligned_ft
    ]
    if missing_ft:
        raise ValueError(
            f"FAIL-CLOSED artist-ID alignment failed: {len(missing_ft)} final_test tracks missing from aligned_ft"
        )

    # FAIL-CLOSED: every in-range val track's current artist must be in aligned_val.
    missing_val = [
        int(t) for t in raw_val_tracks
        if int(cur_aids[int(t)]) not in aligned_val
    ]
    if missing_val:
        raise ValueError(
            f"FAIL-CLOSED artist-ID alignment failed: {len(missing_val)} val tracks missing from aligned_val"
        )

    if raw_ft and not aligned_ft:
        raise ValueError("FAIL-CLOSED: final_test_artist_ids became empty after artist-space alignment")
    if raw_val and not aligned_val:
        raise ValueError("FAIL-CLOSED: val_artist_ids became empty after artist-space alignment")

    # ONE-SHOT: apply the aligned sets in place exactly once and arm the repeat-call guard.
    # A pure no-op (all four input sets empty) changes nothing and leaves the guard disarmed,
    # so a blocklist populated later can still be aligned on its first real call.
    blocklist.final_test_artist_ids = aligned_ft
    blocklist.val_artist_ids = aligned_val
    if raw_ft or raw_val or raw_ft_tracks or raw_val_tracks:
        blocklist.artist_id_space_aligned = True
    return {
        "n_artists_catalog": n_artists,
        "raw_final_test_artist_ids": len(raw_ft),
        "raw_val_artist_ids": len(raw_val),
        "aligned_final_test_artist_ids": len(aligned_ft),
        "aligned_val_artist_ids": len(aligned_val),
        "wave34_old_artists_mapped": len(old_to_cur),
        "wave34_manifest_available": manifest_available,
        "one_shot_guard_armed": blocklist.artist_id_space_aligned,
    }
