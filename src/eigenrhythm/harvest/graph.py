"""genre-agnostic underground graph candidate harvester.

zero hardcoded genres or labels: every seed is derived strictly from the user's library.db
(top-played artists, albums, Quod Libet labels/MBIDs, and Last.fm album MBIDs).

four complementary underground discovery graphs:
  1. MusicBrainz label & compilation co-appearance graph (+ optional Discogs when token configured):
     walks the user's indie/underground labels and multi-artist compilations to find obscure peer
     artists and releases on the exact same circles/imprints (capping per-label dominance).
  2. 2-hop artist neighborhood graph (Deezer /related + ListenBrainz similar artists):
     hop-1 discovers non-headliner scene peers (deep_cut); hop-2 discovers adjacent outside-scene
     underground artists strictly absent from the user's library and listening history (outside).
  3. TF-IDF niche-tag discovery (MusicBrainz artist tags + local genre tags):
     downweights broad macro-tags and queries MusicBrainz + Deezer playlists for data-derived
     niche tags to find outside-scene underground tracks by unheard artists (outside).
  4. known-artist deep cuts:
     least-popular unheard tracks by the user's played artists (capped per artist).

all candidates are resolved to real playable 30s-90s audio previews (Deezer + iTunes fallback)
and strictly deduplicated against local library + YTM history + Last.fm scrobbles."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    import httpx
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    httpx = None  # type: ignore[assignment]
import numpy as np
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - optional for offline ROCm eval venvs
    fuzz = None  # type: ignore[assignment]

from eigenrhythm.config import Config
from eigenrhythm.db import connect
from eigenrhythm.harvest.previews import (
    HeardIndex,
    Http,
    _deezer_track,
    _itunes_track,
    harvest_deep_cuts,
)
from eigenrhythm.textnorm import norm_artist, norm_title, split_artists

log = logging.getLogger(__name__)

# generic macro-labels / corporate majors / placeholders excluded from indie label walks
_SKIP_LABELS = {
    "[no label]", "no label", "[none]", "none", "self-released", "not on label", "unknown",
    "universal", "universal music", "universal music group", "sony", "sony music",
    "sony music entertainment", "warner", "warner music", "warner music group", "warner bros",
    "atlantic", "atlantic records", "columbia", "columbia records", "emi", "interscope",
    "virgin", "virgin records", "polydor", "capitol", "rca", "epic", "island", "def jam",
    "big beat", "big beat records", "konami", "sega", "marvelous!", "marvelous", "bandai",
    "bandai namco", "capcom", "square enix", "nintendo", "avex", "avex trax", "pony canyon",
    "king records", "lantis", "aniplex", "victor entertainment", "flying dog",
}

# overly broad single-word & macro-genre tags excluded from TF-IDF niche-tag discovery
# (100% genre-agnostic: removes top-level umbrella genres & non-musical tags so the crawler
# prioritizes specific subgenres, multi-word niche tags, indie labels, compilations, and 2-hop peers)
_MACRO_TAGS = {
    "electronic", "electronica", "electro", "dubstep", "rock", "pop", "music", "dance",
    "hip hop", "hip-hop", "hiphop", "rap", "metal", "jazz", "classical", "folk", "country",
    "blues", "r&b", "rnb", "soul", "funk", "disco", "reggae", "ska", "indie", "alternative",
    "punk", "grunge", "emo", "goth", "gothic", "ambient", "instrumental", "soundtrack", "ost",
    "score", "film score", "bgm", "vgm", "video game", "video game music", "game", "anime",
    "japanese", "japan", "english", "american", "british", "german", "french", "korean", "dutch",
    "male vocalists", "female vocalists", "vocal", "vocals", "acoustic", "live", "cover", "covers",
    "seen live", "favorites", "favourite", "favourites", "favorite", "experimental", "original",
    "edm", "club", "rave", "bass", "trap", "phonk", "techno", "house", "trance", "hardcore",
    "other", "misc", "unknown", "remix", "remixes", "compilation", "dj", "producer", "beats",
    "lofi", "lo-fi", "chill", "chillout", "downtempo", "world", "latin", "salsa", "opera",
    "j-pop", "jpop", "k-pop", "kpop", "c-pop", "cpop", "synthpop", "electropop", "dance-pop",
    "alternative rock", "indie rock", "pop rock", "hard rock", "classic rock", "soft rock",
    "heavy metal", "death metal", "black metal", "electro house", "progressive house",
    "deep house", "tech house", "future bass", "electronic rock", "singer-songwriter",
}


def is_generic_tag(tag: str) -> bool:
    """True when a tag is an overly broad umbrella/non-musical tag that causes mainstream filler."""
    t = re.sub(r"\s+", " ", (tag or "").strip().casefold())
    if len(t) < 3 or t.isdigit() or t in _MACRO_TAGS:
        return True
    # reject bare decades/years like "2020s", "90s", "2024"
    if re.fullmatch(r"(?:19|20)?\d{2}s?", t):
        return True
    return False


def is_generic_tag_seed(query: str | None) -> bool:
    """True when a candidate's provenance query came from an excluded broad tag seed (`tag:<macro>`)."""
    q = (query or "").strip()
    for prefix in ("tag:", "mb-tag:"):
        if q.casefold().startswith(prefix):
            return is_generic_tag(q[len(prefix):])
    return False

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _clean_artist_display(name: str) -> str:
    return re.split(r"\s*(?:,|&|\bfeat\.?|\bft\.?|\bx\b|\bvs\.?)\s*", name or "", maxsplit=1, flags=re.I)[0].strip()


def _is_generic_label(name: str) -> bool:
    low = (name or "").strip().casefold()
    if len(low) < 2 or low in _SKIP_LABELS:
        return True
    if any(low.startswith(p) for p in ("universal ", "sony ", "warner ", "atlantic ", "columbia ", "konami ", "avex ")):
        return True
    # reject catalog-number-only lines like "UOMNK-001"
    if re.fullmatch(r"[a-z]{2,8}[-_ ]?\d{2,5}[a-z]?", low):
        return True
    return False


# ---------------------------------------------------------------- API clients


class MusicBrainzClient:
    """polite MusicBrainz WS/2 JSON client respecting the 1 req/s rate limit."""

    def __init__(self, user_agent: str, base_url: str = "https://musicbrainz.org/ws/2",
                 min_interval: float = 1.08, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = Http(user_agent, min_interval=min_interval, transport=transport)

    def get(self, path: str, **params) -> dict:
        params["fmt"] = "json"
        return self.http.json(f"{self.base_url}/{path.lstrip('/')}", **params)

    def search_label(self, name: str) -> dict | None:
        data = self.get("label", query=f'label:"{name}"', limit=5)
        best, best_sc = None, 0.0
        n_low = name.casefold()
        for lb in data.get("labels", []):
            sc = fuzz.ratio((lb.get("name") or "").casefold(), n_low)
            if sc > best_sc:
                best, best_sc = lb, sc
        return best if best and best_sc >= 85 else None

    def label_releases(self, label_mbid: str, limit: int = 35, offset: int = 0) -> tuple[int, list[dict]]:
        data = self.get("release", label=label_mbid, inc="artist-credits+release-groups", limit=limit, offset=offset)
        return int(data.get("release-count") or 0), data.get("releases", [])

    def label_artist_count(self, label_mbid: str) -> int | None:
        """Query MusicBrainz for the number of distinct artists associated with a label."""
        data = self.get("artist", label=label_mbid, limit=1)
        if "artist-count" in data:
            return int(data["artist-count"])
        return None

    def release_details(self, release_mbid: str) -> dict:
        if not _UUID_RE.match(release_mbid or ""):
            return {}
        return self.get(f"release/{release_mbid}", inc="labels+recordings+artist-credits+release-groups")

    def artist_info(self, artist_mbid: str) -> dict:
        if not _UUID_RE.match(artist_mbid or ""):
            return {}
        return self.get(f"artist/{artist_mbid}", inc="tags+releases")

    def artist_url_rels(self, artist_mbid: str) -> dict:
        if not _UUID_RE.match(artist_mbid or ""):
            return {}
        return self.get(f"artist/{artist_mbid}", inc="url-rels+tags")

    def label_url_rels(self, label_mbid: str) -> dict:
        if not _UUID_RE.match(label_mbid or ""):
            return {}
        return self.get(f"label/{label_mbid}", inc="url-rels")

    def search_artist(self, name: str) -> dict | None:
        data = self.get("artist", query=f'artist:"{name}"', limit=5)
        best, best_sc = None, 0.0
        n_low = norm_artist(name)
        for ar in data.get("artists", []):
            sc = fuzz.ratio(norm_artist(ar.get("name") or ""), n_low)
            if sc > best_sc:
                best, best_sc = ar, sc
        return best if best and best_sc >= 88 else None

    @staticmethod
    def extract_streaming_urls(relations: list[dict]) -> dict[str, list[str]]:
        """Extract public Bandcamp and SoundCloud URLs from MusicBrainz url-rels."""
        out: dict[str, list[str]] = {"bandcamp": [], "soundcloud": []}
        seen: set[str] = set()
        for rel in relations or []:
            url_obj = rel.get("url") or {}
            res = (url_obj.get("resource") or "").strip()
            if not res or res in seen:
                continue
            low = res.casefold()
            if "bandcamp.com" in low and not any(x in low for x in ("/merch", "/community", "/follow")):
                seen.add(res)
                out["bandcamp"].append(res)
            elif "soundcloud.com/" in low and not any(x in low for x in ("/likes", "/following", "/followers")):
                seen.add(res)
                out["soundcloud"].append(res)
        return out

    def tag_artists(self, tag: str, limit: int = 25) -> list[dict]:
        data = self.get("artist", query=f'tag:"{tag}"', limit=limit)
        return data.get("artists", [])


class DiscogsClient:
    """optional Discogs API client (active only when harvest.discogs_token_file is configured)."""

    def __init__(self, token: str, user_agent: str, base_url: str = "https://api.discogs.com",
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = Http(user_agent, min_interval=1.05, transport=transport)
        self.http.c.headers["Authorization"] = f"Discogs token={token}"

    def label_artists(self, label_name: str, limit: int = 25) -> list[tuple[str, str]]:
        """return [(artist, release_title)] for an indie label on Discogs."""
        srch = self.http.json(f"{self.base_url}/database/search", q=label_name, type="label", per_page=5)
        results = srch.get("results", [])
        if not results:
            return []
        best = max(results, key=lambda r: fuzz.ratio((r.get("title") or "").casefold(), label_name.casefold()))
        if fuzz.ratio((best.get("title") or "").casefold(), label_name.casefold()) < 85:
            return []
        lid = best.get("id")
        if not lid:
            return []
        rels = self.http.json(f"{self.base_url}/labels/{lid}/releases", per_page=limit).get("releases", [])
        out = []
        for r in rels:
            a = (r.get("artist") or "").strip()
            t = (r.get("title") or "").strip()
            if a and a.casefold() != "various":
                out.append((a, t))
        return out


# ---------------------------------------------------------------- DB seed extraction (zero hardcoding)


def ranked_user_artists(con, limit: int = 80) -> list[tuple[str, float]]:
    """rank the user's artists by combined plays across YTM, Last.fm, and Quod Libet."""
    scores: Counter[str] = Counter()
    display: dict[str, str] = {}
    for r in con.execute(
        "SELECT t.artist, COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0) AS plays "
        "FROM tracks t LEFT JOIN track_stats ts ON ts.track_id=t.id "
        "LEFT JOIN quodlibet_tracks q ON q.track_id=t.id WHERE t.norm_artist != ''"
    ):
        a_disp = _clean_artist_display(r["artist"])
        na = norm_artist(a_disp)
        if len(na) < 2:
            continue
        scores[na] += float(r["plays"] or 0) + 0.2
        display.setdefault(na, a_disp)
    for r in con.execute("SELECT artist, COUNT(*) AS c FROM lastfm_scrobbles WHERE norm_artist != '' GROUP BY norm_artist"):
        a_disp = _clean_artist_display(r["artist"])
        na = norm_artist(a_disp)
        if len(na) < 2:
            continue
        scores[na] += float(r["c"]) * 0.5
        display.setdefault(na, a_disp)
    return [(display[na], sc) for na, sc in scores.most_common(limit)]


def _kmeans_cosine(X: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> np.ndarray:
    """Deterministic spherical k-means++ over L2-normalized rows (pure numpy, zero extra deps)."""
    n = X.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    k = max(1, min(k, n))
    Xn = X.astype(np.float32)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, Xn.shape[1]), dtype=np.float32)
    # deterministic k-means++ init (farthest-weighted cosine distance)
    idx0 = int(rng.integers(0, n))
    centers[0] = Xn[idx0]
    min_d = np.maximum(1.0 - (Xn @ centers[0]), 0.0)
    for c in range(1, k):
        probs = min_d ** 2
        s = float(probs.sum())
        if s <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=probs / s))
        centers[c] = Xn[idx]
        d = np.maximum(1.0 - (Xn @ centers[c]), 0.0)
        min_d = np.minimum(min_d, d)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = Xn @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                mu = Xn[mask].mean(axis=0)
                norm = float(np.linalg.norm(mu))
                if norm > 1e-8:
                    centers[c] = mu / norm
    return labels


def _artist_embedding_clusters(
    con,
    emb_dir: Path | None,
    artist_keys: list[str],
    n_clusters: int = 10,
) -> dict[str, int]:
    """Cluster user library artists into K acoustic/semantic taste facets using existing embeddings."""
    if emb_dir is None:
        return {}
    lib_npz = Path(emb_dir) / "library.npz"
    if not lib_npz.exists():
        return {}
    try:
        with np.load(lib_npz, allow_pickle=False) as d:
            keys = d["keys"].tolist()
            omar = np.array(d["omar"], dtype=np.float32)
            mulan = np.array(d["mulan"], dtype=np.float32)
    except Exception:  # noqa: BLE001
        return {}
    tid_to_row: dict[int, int] = {}
    for i, k in enumerate(keys):
        if isinstance(k, str) and k.startswith("track:"):
            try:
                tid_to_row[int(k.split(":", 1)[1])] = i
            except ValueError:
                pass
    if not tid_to_row:
        return {}

    art_om: dict[str, list[np.ndarray]] = defaultdict(list)
    art_mu: dict[str, list[np.ndarray]] = defaultdict(list)
    want = set(artist_keys)
    for r in con.execute("SELECT id, artist FROM tracks WHERE artist IS NOT NULL AND artist != ''"):
        row_i = tid_to_row.get(int(r["id"]))
        if row_i is None:
            continue
        na = norm_artist(_clean_artist_display(r["artist"]))
        if na not in want:
            continue
        om = omar[row_i].mean(axis=(0, 1)) if omar.ndim == 4 else omar[row_i].reshape(-1)
        mu = mulan[row_i].mean(axis=0) if mulan.ndim == 3 else mulan[row_i].reshape(-1)
        art_om[na].append(np.asarray(om, dtype=np.float32))
        art_mu[na].append(np.asarray(mu, dtype=np.float32))

    if len(art_mu) < 6:
        return {}
    ordered_na = sorted(art_mu.keys())
    X_mu = np.stack([np.mean(art_mu[na], axis=0) for na in ordered_na], axis=0)
    X_om = np.stack([np.mean(art_om[na], axis=0) for na in ordered_na], axis=0)
    # Center MuLan and drop loudness PC1 from OMAR-RQ before clustering (MISC-01)
    X_mu = X_mu - X_mu.mean(axis=0, keepdims=True)
    X_mu /= np.linalg.norm(X_mu, axis=1, keepdims=True) + 1e-8
    X_om = X_om - X_om.mean(axis=0, keepdims=True)
    if len(ordered_na) >= 8:
        _, _, vt = np.linalg.svd(X_om.astype(np.float64), full_matrices=False)
        pc1 = vt[0:1].astype(np.float32)
        X_om = X_om - (X_om @ pc1.T) * pc1
    X_om /= np.linalg.norm(X_om, axis=1, keepdims=True) + 1e-8
    X = np.concatenate([X_mu, 0.35 * X_om], axis=1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    k = min(max(2, n_clusters), max(2, len(ordered_na) // 4))
    labels = _kmeans_cosine(X, k=k, seed=42)
    return {na: int(lbl) for na, lbl in zip(ordered_na, labels)}


def stratified_user_artists(
    con,
    emb_dir: Path | None = None,
    limit: int = 160,
    n_clusters: int = 10,
) -> list[tuple[str, float, int]]:
    """Return [(display_name, weight, facet_id)] balanced across distinct taste facets & playcount tiers.

    100% genre-agnostic: uses existing library embeddings (k-means taste facets) when available,
    falling back to balanced playcount tiers (head / mid / long-tail), and round-robins across
    facets so no single high-playcount cluster monopolizes candidate harvesting.
    """
    scores: Counter[str] = Counter()
    display: dict[str, str] = {}
    for r in con.execute(
        "SELECT t.artist, COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0) AS plays "
        "FROM tracks t LEFT JOIN track_stats ts ON ts.track_id=t.id "
        "LEFT JOIN quodlibet_tracks q ON q.track_id=t.id WHERE t.norm_artist != ''"
    ):
        a_disp = _clean_artist_display(r["artist"])
        na = norm_artist(a_disp)
        if len(na) < 2:
            continue
        scores[na] += float(r["plays"] or 0) + 0.25
        display.setdefault(na, a_disp)
    for r in con.execute(
        "SELECT artist, COUNT(*) AS c FROM lastfm_scrobbles WHERE norm_artist != '' GROUP BY norm_artist"
    ):
        a_disp = _clean_artist_display(r["artist"])
        na = norm_artist(a_disp)
        if len(na) < 2:
            continue
        scores[na] += float(r["c"]) * 0.5
        display.setdefault(na, a_disp)
    for tbl in ("spotify_plays", "listenbrainz_listens"):
        try:
            for r in con.execute(
                f"SELECT artist, COUNT(*) AS c FROM {tbl} WHERE norm_artist != '' GROUP BY norm_artist"
            ):
                a_disp = _clean_artist_display(r["artist"])
                na = norm_artist(a_disp)
                if len(na) < 2:
                    continue
                scores[na] += float(r["c"]) * 0.5
                display.setdefault(na, a_disp)
        except Exception:  # noqa: BLE001
            pass

    if not scores:
        return []

    ranked_all = [na for na, _ in scores.most_common()]
    clusters = _artist_embedding_clusters(con, emb_dir, ranked_all, n_clusters=n_clusters)

    buckets: dict[int, list[str]] = defaultdict(list)
    if clusters:
        unclustered_id = max(clusters.values()) + 1
        for na in ranked_all:
            cid = clusters.get(na, unclustered_id)
            buckets[cid].append(na)
    else:
        # Fallback: 3 balanced playcount tiers (head 25%, mid 40%, long-tail 35%)
        n = len(ranked_all)
        c1 = max(1, int(n * 0.25))
        c2 = max(c1 + 1, int(n * 0.65))
        for i, na in enumerate(ranked_all):
            tid = 0 if i < c1 else (1 if i < c2 else 2)
            buckets[tid].append(na)

    # Within each facet, interleave head, mid, and long-tail so we don't only take the top 2 artists
    ordered_buckets: dict[int, list[str]] = {}
    for cid, members in sorted(buckets.items()):
        m = len(members)
        if m <= 6:
            ordered_buckets[cid] = members
        else:
            t1 = members[: max(2, m // 3)]
            t2 = members[max(2, m // 3) : max(4, (2 * m) // 3)]
            t3 = members[max(4, (2 * m) // 3) :]
            mixed: list[str] = []
            max_len = max(len(t1), len(t2), len(t3))
            for i in range(max_len):
                if i < len(t1):
                    mixed.append(t1[i])
                if i < len(t2):
                    mixed.append(t2[i])
                if i < len(t3):
                    mixed.append(t3[i])
            ordered_buckets[cid] = mixed

    # Round-robin across all facets up to limit
    out: list[tuple[str, float, int]] = []
    seen: set[str] = set()
    cids = sorted(ordered_buckets.keys())
    ptrs = {cid: 0 for cid in cids}
    while len(out) < limit:
        progressed = False
        for cid in cids:
            arr = ordered_buckets[cid]
            while ptrs[cid] < len(arr) and arr[ptrs[cid]] in seen:
                ptrs[cid] += 1
            if ptrs[cid] < len(arr):
                na = arr[ptrs[cid]]
                ptrs[cid] += 1
                seen.add(na)
                out.append((display[na], float(scores[na]), cid))
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
    return out


def seed_labels_from_db(con, limit: int = 20) -> list[tuple[str, float]]:
    """extract the user's top-played indie labels from quodlibet_tracks (zero hardcoding)."""
    weights: Counter[str] = Counter()
    display: dict[str, str] = {}
    for r in con.execute(
        "SELECT q.label, COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0) AS plays "
        "FROM quodlibet_tracks q LEFT JOIN track_stats ts ON ts.track_id=q.track_id "
        "WHERE q.label IS NOT NULL AND q.label != ''"
    ):
        w = 1.0 + math.log1p(max(0, int(r["plays"] or 0)))
        for part in str(r["label"]).splitlines():
            p = part.strip()
            if _is_generic_label(p):
                continue
            k = p.casefold()
            weights[k] += w
            display.setdefault(k, p)
    return [(display[k], w) for k, w in weights.most_common(limit)]


def seed_album_mbids_from_db(con, limit: int = 25) -> list[tuple[str, float]]:
    """top-played MusicBrainz release UUIDs from Quod Libet and Last.fm scrobbles."""
    weights: Counter[str] = Counter()
    for r in con.execute(
        "SELECT q.mb_album_id, SUM(COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0)) AS plays, COUNT(*) AS n "
        "FROM quodlibet_tracks q LEFT JOIN track_stats ts ON ts.track_id=q.track_id "
        "WHERE q.mb_album_id IS NOT NULL AND q.mb_album_id != '' GROUP BY q.mb_album_id"
    ):
        mbid = r["mb_album_id"].strip().splitlines()[0].strip()
        if _UUID_RE.match(mbid):
            weights[mbid] += float(r["plays"] or 0) + 0.5 * float(r["n"])
    for r in con.execute(
        "SELECT album_mbid, COUNT(*) AS c FROM lastfm_scrobbles "
        "WHERE album_mbid IS NOT NULL AND album_mbid != '' GROUP BY album_mbid"
    ):
        mbid = r["album_mbid"].strip()
        if _UUID_RE.match(mbid):
            weights[mbid] += float(r["c"])
    return weights.most_common(limit)


def seed_artist_mbids_from_db(con, limit: int = 25) -> list[tuple[str, float]]:
    """top-played MusicBrainz artist UUIDs from quodlibet_tracks."""
    weights: Counter[str] = Counter()
    for r in con.execute(
        "SELECT q.mb_artist_id, SUM(COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0)) AS plays, COUNT(*) AS n "
        "FROM quodlibet_tracks q LEFT JOIN track_stats ts ON ts.track_id=q.track_id "
        "WHERE q.mb_artist_id IS NOT NULL AND q.mb_artist_id != '' GROUP BY q.mb_artist_id"
    ):
        for mbid in str(r["mb_artist_id"]).splitlines():
            mbid = mbid.strip()
            if _UUID_RE.match(mbid):
                weights[mbid] += float(r["plays"] or 0) + 0.3 * float(r["n"])
    return weights.most_common(limit)


def extract_niche_tags(con, mb: MusicBrainzClient | None, artist_mbids: list[tuple[str, float]],
                       limit: int = 12) -> list[str]:
    """compute TF-IDF-style niche tags from MusicBrainz artist tags + local genre tags (zero hardcoding)."""
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    n_docs = 0

    # 1. local genre tags from quodlibet_tracks
    for r in con.execute(
        "SELECT q.genre, COALESCE(ts.play_count, 0) + COALESCE(q.play_count, 0) AS plays "
        "FROM quodlibet_tracks q LEFT JOIN track_stats ts ON ts.track_id=q.track_id "
        "WHERE q.genre IS NOT NULL AND q.genre != ''"
    ):
        w = 0.5 + math.log1p(max(0, int(r["plays"] or 0)))
        parts = re.split(r"[\n;,/]+", str(r["genre"]))
        seen_doc: set[str] = set()
        for raw in parts:
            t = re.sub(r"\s+", " ", raw.strip().casefold())
            if is_generic_tag(t):
                continue
            tf[t] += w
            if t not in seen_doc:
                df[t] += 1
                seen_doc.add(t)
        if seen_doc:
            n_docs += 1

    # 2. MusicBrainz community tags on the user's top-played artists
    if mb is not None:
        for mbid, weight in artist_mbids[:18]:
            info = mb.artist_info(mbid)
            tags = info.get("tags", [])
            if not tags:
                continue
            n_docs += 1
            seen_doc = set()
            for tg in tags:
                name = re.sub(r"\s+", " ", (tg.get("name") or "").strip().casefold())
                cnt = max(1, int(tg.get("count") or 1))
                if is_generic_tag(name):
                    continue
                tf[name] += math.log1p(weight) * math.log1p(cnt) * 2.5
                if name not in seen_doc:
                    df[name] += 1
                    seen_doc.add(name)

    if not tf:
        return []
    # prefer specific niche tags: strong user TF, penalize high-DF broad tags, strongly prefer multi-word/hyphenated subgenres
    scored: list[tuple[float, str]] = []
    denom = max(n_docs, 5)
    for tag, score in tf.items():
        frac = df[tag] / denom
        idf = math.log((denom + 1.0) / (df[tag] + 1.0)) + 0.5
        if frac > 0.35:
            idf *= 0.25
        # multi-word / hyphenated subgenre tags are much more specific than single-word tags
        specificity = 1.60 if (" " in tag or "-" in tag) else 0.75
        scored.append((score * idf * specificity, tag))
    scored.sort(reverse=True)
    return [t for _, t in scored[:limit]]


# ---------------------------------------------------------------- Preview resolution


def resolve_artist_tracks(http: Http, cfg: Config, heard: HeardIndex, artist_name: str,
                          bucket: str, query: str, per_artist: int = 3,
                          deezer_id: int | None = None, prefer_deep: bool = True,
                          exclude_heard_artists: bool = False,
                          target_titles: list[str] | None = None) -> list[dict]:
    """resolve playable previews for an artist via Deezer with iTunes Search fallback."""
    if exclude_heard_artists:
        arts = split_artists(artist_name) or [norm_artist(artist_name)]
        if any(a in heard.heard_artists for a in arts):
            return []
    base = cfg.get("harvest.deezer_base")
    na = norm_artist(artist_name)
    pool: list[dict] = []

    # 1. if we have specific obscure titles (e.g. from a compilation), resolve them directly first
    for tt in (target_titles or [])[:per_artist * 2]:
        if heard.heard(artist_name, tt):
            continue
        res = http.json(f"{base}/search/track", q=f'artist:"{artist_name}" track:"{tt}"', limit=4).get("data", [])
        hit = None
        for t in res:
            if fuzz.ratio(norm_artist((t.get("artist") or {}).get("name")), na) >= 82 and fuzz.ratio(norm_title(t.get("title")), norm_title(tt)) >= 80:
                hit = _deezer_track(t, bucket, query)
                if hit:
                    break
        if hit:
            pool.append(hit)
        if len(pool) >= per_artist:
            break

    # 2. Deezer artist catalog
    if len(pool) < per_artist:
        aid = deezer_id
        if aid is None:
            res = http.json(f"{base}/search/artist", q=artist_name, limit=5).get("data", [])
            best = max(res, key=lambda a: fuzz.ratio(norm_artist(a["name"]), na), default=None)
            if best and fuzz.ratio(norm_artist(best["name"]), na) >= 88:
                aid = best["id"]
        if aid is not None:
            top = http.json(f"{base}/artist/{aid}/top", limit=40).get("data", [])
            for t in top:
                c = _deezer_track(t, bucket, query)
                if c:
                    pool.append(c)
            if prefer_deep and len(pool) < 15:
                for alb in http.json(f"{base}/artist/{aid}/albums", limit=8).get("data", [])[:4]:
                    for t in http.json(f"{base}/album/{alb['id']}/tracks", limit=40).get("data", []):
                        t.setdefault("album", {"title": alb.get("title")})
                        if (t.get("artist") or {}).get("id") == aid:
                            c = _deezer_track(t, bucket, query)
                            if c:
                                pool.append(c)

    # 3. iTunes Search fallback (great coverage for indie / doujin / Japanese / Bandcamp releases)
    if len(pool) < per_artist:
        it = http.json(f"{cfg.get('harvest.itunes_base')}/search", term=artist_name, entity="song", limit=30)
        for t in it.get("results", []):
            if fuzz.ratio(norm_artist(t.get("artistName")), na) >= 88:
                c = _itunes_track(t, bucket, query)
                if c:
                    pool.append(c)

    # dedup + filter heard (rank <= 0 / iTunes unknown rank sorted after known-rank Deezer deep cuts)
    ordered = (
        sorted(pool, key=lambda c: (0 if (c.get("rank") or 0) > 0 else 1, c.get("rank") or 0))
        if prefer_deep
        else pool
    )
    picked, seen_t = [], set()
    for c in ordered:
        nt = norm_title(c["title"])
        if not nt or nt in seen_t or heard.heard(c["artist"], c["title"]):
            continue
        if exclude_heard_artists:
            c_arts = split_artists(c["artist"]) or [norm_artist(c["artist"])]
            if any(a in heard.heard_artists for a in c_arts):
                continue
        seen_t.add(nt)
        picked.append(c)
        if len(picked) >= per_artist:
            break
    return picked


# ---------------------------------------------------------------- Graph edge persistence


def save_graph_edges(con, edges: list[tuple[str, str, str, float, str]]) -> int:
    """Persist catalog-level graph edges (src_artist, edge_type, target, weight, source) into graph_edges."""
    if not edges:
        return 0
    cleaned: dict[tuple[str, str, str], tuple[float, str]] = {}
    for src, etype, tgt, w, prov in edges:
        s = norm_artist(src)
        t = (tgt or "").strip().casefold()
        if not s or not t or len(s) < 2 or len(t) < 2:
            continue
        if etype == "neighbor":
            t = norm_artist(tgt)
            if not t or s == t:
                continue
        key = (s, etype, t)
        prev = cleaned.get(key)
        if prev is None or float(w) > prev[0]:
            cleaned[key] = (float(w), prov)
    if not cleaned:
        return 0
    con.executemany(
        "INSERT INTO graph_edges (src_artist, edge_type, target, weight, source) VALUES (?,?,?,?,?) "
        "ON CONFLICT(src_artist, edge_type, target) DO UPDATE SET "
        "weight = MAX(graph_edges.weight, excluded.weight), "
        "source = CASE WHEN excluded.weight > graph_edges.weight THEN excluded.source ELSE graph_edges.source END",
        [(s, et, t, w, p) for (s, et, t), (w, p) in cleaned.items()],
    )
    con.commit()
    return len(cleaned)


def populate_local_graph_edges(con) -> dict:
    """Extract purely catalog-level graph edges already present in library.db (zero listening counts used)."""
    edges: list[tuple[str, str, str, float, str]] = []

    # 1. Indie labels & release-group MBIDs from quodlibet_tracks
    for r in con.execute(
        "SELECT t.artist, t.album_artist, q.label, q.mb_album_id "
        "FROM tracks t JOIN quodlibet_tracks q ON q.track_id=t.id"
    ):
        arts = set(split_artists(r["artist"])) | ({norm_artist(r["artist"])} if r["artist"] else set())
        arts.discard("")
        arts.discard("various artists")
        if r["label"]:
            for part in str(r["label"]).splitlines():
                p = part.strip()
                if not _is_generic_label(p):
                    lk = p.casefold()
                    for a in arts:
                        edges.append((a, "label", lk, 1.0, "quodlibet"))
        if r["mb_album_id"]:
            mbid = str(r["mb_album_id"]).strip().splitlines()[0].strip().lower()
            if _UUID_RE.match(mbid):
                for a in arts:
                    edges.append((a, "release_group", mbid, 1.0, "quodlibet"))

    # 2. Multi-artist compilation folders/albums & co-credited artist collaborations in tracks
    folder_artists: dict[str, set[str]] = defaultdict(set)
    album_artists: dict[str, set[str]] = defaultdict(set)
    for r in con.execute("SELECT folder, album, artist FROM tracks WHERE artist IS NOT NULL AND artist != ''"):
        arts = [a for a in split_artists(r["artist"]) if a and a != "various artists"]
        if not arts:
            na = norm_artist(r["artist"])
            if na and na != "various artists":
                arts = [na]
        for a in arts:
            if r["folder"]:
                folder_artists[r["folder"].casefold()].add(a)
            if r["album"] and len(r["album"].strip()) >= 3:
                album_artists[r["album"].strip().casefold()].add(a)
        if len(arts) >= 2:
            for i in range(len(arts)):
                for j in range(i + 1, len(arts)):
                    edges.append((arts[i], "neighbor", arts[j], 1.2, "collab"))
                    edges.append((arts[j], "neighbor", arts[i], 1.2, "collab"))

    for fkey, aset in folder_artists.items():
        if 3 <= len(aset) <= 150:
            ck = f"folder:{fkey}"
            for a in aset:
                edges.append((a, "compilation", ck, 1.0, "local_comp"))
    for akey, aset in album_artists.items():
        if 3 <= len(aset) <= 150:
            ck = f"album:{akey}"
            for a in aset:
                edges.append((a, "compilation", ck, 1.0, "local_comp"))

    # 3. MusicBrainz album MBIDs from lastfm_scrobbles (catalog artist <-> release co-appearance)
    mb_album_arts: dict[str, set[str]] = defaultdict(set)
    for r in con.execute(
        "SELECT artist, album_mbid FROM lastfm_scrobbles WHERE album_mbid IS NOT NULL AND album_mbid != ''"
    ):
        mbid = str(r["album_mbid"]).strip().lower()
        if not _UUID_RE.match(mbid):
            continue
        for a in split_artists(r["artist"]) or [norm_artist(r["artist"])]:
            if a and a != "various artists":
                mb_album_arts[mbid].add(a)
    for mbid, aset in mb_album_arts.items():
        if 2 <= len(aset) <= 150:
            for a in aset:
                edges.append((a, "release_group", mbid, 1.0, "lastfm_mbid"))

    # 4. Candidate provenance & co-credits (mb-label:, mb-comp:, hop1:, hop2:, slskd-peer:)
    for r in con.execute("SELECT artist, query FROM candidates WHERE artist IS NOT NULL AND artist != ''"):
        arts = [a for a in split_artists(r["artist"]) if a and a != "various artists"]
        if not arts:
            na = norm_artist(r["artist"])
            if na and na != "various artists":
                arts = [na]
        if len(arts) >= 2:
            for i in range(len(arts)):
                for j in range(i + 1, len(arts)):
                    edges.append((arts[i], "neighbor", arts[j], 1.0, "cand_collab"))
                    edges.append((arts[j], "neighbor", arts[i], 1.0, "cand_collab"))
        q = (r["query"] or "").strip()
        if not q or ":" not in q:
            continue
        pref, val = q.split(":", 1)
        pref_l = pref.casefold()
        val_s = val.strip()
        if not val_s:
            continue
        if pref_l in ("mb-label", "discogs-label") and not _is_generic_label(val_s):
            for a in arts:
                edges.append((a, "label", val_s.casefold(), 1.0, pref_l))
        elif pref_l == "mb-comp":
            for a in arts:
                edges.append((a, "compilation", f"mb:{val_s.casefold()}", 1.0, "mb-comp"))
        elif pref_l in ("hop1", "hop2"):
            na_seed = norm_artist(val_s)
            if na_seed:
                w = 1.0 if pref_l == "hop1" else 0.7
                for a in arts:
                    edges.append((a, "neighbor", na_seed, w, pref_l))
                    edges.append((na_seed, "neighbor", a, w, pref_l))
        elif pref_l == "slskd-peer":
            for a in arts:
                edges.append((a, "peer_folder", val_s.casefold(), 1.0, "slskd"))

    n_saved = save_graph_edges(con, edges)
    counts = dict(con.execute("SELECT edge_type, COUNT(*) FROM graph_edges GROUP BY edge_type").fetchall())
    return {"saved": n_saved, "by_type": counts}


def enrich_catalog_neighbors(
    cfg: Config,
    *,
    limit_artists: int = 450,
    http: Http | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Politely fetch catalog-level Deezer /related artist neighbors for library & history artists
    not yet present in graph_edges. Purely catalog metadata (zero user listening labels)."""
    con = connect(cfg.path("paths.db"))
    base = cfg.get("harvest.deezer_base", "https://api.deezer.com")
    ua = cfg.get("harvest.user_agent", "eigenrhythm/0.5 (+https://github.com/)")
    http = http or Http(ua, min_interval=0.11, transport=transport)

    already = {
        r[0] for r in con.execute(
            "SELECT DISTINCT src_artist FROM graph_edges WHERE edge_type='neighbor' AND source='deezer_rel'"
        )
    }
    artists: dict[str, str] = {}
    for r in con.execute("SELECT artist FROM tracks WHERE artist IS NOT NULL AND artist != ''"):
        disp = _clean_artist_display(r["artist"])
        na = norm_artist(disp)
        if na and len(na) >= 2 and na not in already and na not in artists:
            artists[na] = disp
    for r in con.execute("SELECT artist FROM candidates WHERE bucket='history' AND artist IS NOT NULL AND artist != ''"):
        disp = _clean_artist_display(r["artist"])
        na = norm_artist(disp)
        if na and len(na) >= 2 and na not in already and na not in artists:
            artists[na] = disp

    todo = list(artists.items())[:limit_artists]
    edges: list[tuple[str, str, str, float, str]] = []
    queried = matched = 0
    for na, disp in todo:
        queried += 1
        res = http.json(f"{base}/search/artist", q=disp, limit=5).get("data", [])
        best = max(res, key=lambda a: fuzz.ratio(norm_artist(a.get("name")), na), default=None)
        if not best or fuzz.ratio(norm_artist(best.get("name")), na) < 88:
            continue
        matched += 1
        rel = http.json(f"{base}/artist/{best['id']}/related", limit=25).get("data", [])
        for rank_i, a in enumerate(rel):
            nb = norm_artist(a.get("name") or "")
            if not nb or nb == na or len(nb) < 2:
                continue
            w = 1.0 / (1.0 + 0.08 * rank_i)
            edges.append((na, "neighbor", nb, w, "deezer_rel"))
            edges.append((nb, "neighbor", na, w, "deezer_rel"))
        if queried % 50 == 0 and edges:
            save_graph_edges(con, edges)
            edges.clear()
            log.info("catalog neighbor enrich %d/%d (matched=%d)", queried, len(todo), matched)

    if edges:
        save_graph_edges(con, edges)
    total = con.execute("SELECT COUNT(*) FROM graph_edges WHERE edge_type='neighbor'").fetchone()[0]
    con.close()
    return {"queried": queried, "matched": matched, "neighbor_edges_total": total}


# ---------------------------------------------------------------- Graph harvesters


def harvest_label_compilation_graph(
    con, mb: MusicBrainzClient, http: Http, cfg: Config, heard: HeardIndex,
    discogs: DiscogsClient | None = None,
    allow_unresolved: bool = False,
) -> tuple[list[dict], dict]:
    """walk indie labels and multi-artist compilations from the user's library via MusicBrainz (+ optional Discogs)."""
    max_labels = int(cfg.get("harvest.mb_max_labels", 16))
    max_albums = int(cfg.get("harvest.mb_max_compilations", 18))
    max_label_releases = int(cfg.get("harvest.mb_max_label_releases", 4000))
    max_label_artists = int(cfg.get("harvest.max_label_artists", 500))
    per_label_cap = int(cfg.get("harvest.max_per_label", 32))
    per_artist = int(cfg.get("harvest.graph_per_artist", 3))
    max_peers_per_label = int(cfg.get("harvest.max_peers_per_label", 28))

    discovered_labels: dict[str, tuple[str, str | None]] = {}  # lower_name -> (display_name, mbid_or_None)
    peer_artists: dict[str, dict] = {}  # norm_artist -> {name, query, titles, label_key}
    graph_edges: list[tuple[str, str, str, float, str]] = []

    # A. seed labels directly from DB tags (skip dominant single-label monopoly via cap below)
    for lname, _ in seed_labels_from_db(con, limit=max_labels):
        discovered_labels[lname.casefold()] = (lname, None)

    # B. inspect top-played album MBIDs -> discover indie labels AND multi-artist compilation peers!
    comp_count = 0
    for alb_mbid, _ in seed_album_mbids_from_db(con, limit=max_albums):
        rel = mb.release_details(alb_mbid)
        if not rel:
            continue
        rel_title = rel.get("title") or alb_mbid[:8]
        rg_id = (rel.get("release-group") or {}).get("id")
        rel_labels: list[str] = []
        # harvest labels from this release
        for li in rel.get("label-info", []):
            lb = li.get("label") or {}
            lname = (lb.get("name") or "").strip()
            lmbid = lb.get("id")
            if lname and not _is_generic_label(lname):
                rel_labels.append(lname.casefold())
                if lname.casefold() not in discovered_labels:
                    discovered_labels[lname.casefold()] = (lname, lmbid)
        # extract all track-level credited artists on multi-artist compilations
        track_artists: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for med in rel.get("media", []):
            for tr in med.get("tracks", []):
                tr_title = tr.get("title") or (tr.get("recording") or {}).get("title") or ""
                ac = tr.get("artist-credit") or (tr.get("recording") or {}).get("artist-credit") or []
                for credit in ac:
                    if not isinstance(credit, dict):
                        continue
                    aname = (credit.get("name") or (credit.get("artist") or {}).get("name") or "").strip()
                    na = norm_artist(aname)
                    if na and na != "various artists" and len(na) >= 2:
                        track_artists[na].append((aname, tr_title))
        if len(track_artists) >= 4:
            comp_count += 1
            comp_key = f"mb:{rel_title.casefold()}"
            for na, items in track_artists.items():
                # persist catalog edges for ALL artists on the compilation (bridges heard <-> unheard)
                graph_edges.append((na, "compilation", comp_key, 1.0, "mb-comp"))
                if rg_id:
                    graph_edges.append((na, "release_group", rg_id.lower(), 1.0, "mb-comp"))
                for lk in rel_labels:
                    graph_edges.append((na, "label", lk, 1.0, "mb-comp"))
                if na in heard.heard_artists:
                    continue
                aname = items[0][0]
                titles = [t for _, t in items if t]
                entry = peer_artists.setdefault(na, {"name": aname, "query": f"mb-comp:{rel_title}",
                                                     "titles": [], "label_key": f"comp:{rel_title.casefold()}"})
                entry["titles"].extend(titles[:5])

    # C. walk indie labels on MusicBrainz -> find peer artists on those exact labels!
    labels_walked = 0
    for lkey, (lname, lmbid) in list(discovered_labels.items())[:max_labels]:
        if not lmbid:
            lb = mb.search_label(lname)
            if not lb:
                continue
            lmbid = lb.get("id")
        if not lmbid:
            continue
        total_rel, rels = mb.label_releases(lmbid, limit=60)
        if total_rel > max_label_releases:
            log.info("skipping megacorp label %s (%d releases > %d)", lname, total_rel, max_label_releases)
            continue
        if max_label_artists > 0:
            n_label_artists = mb.label_artist_count(lmbid)
            if n_label_artists is None:
                distinct_in_rels = {
                    norm_artist((c.get("name") or (c.get("artist") or {}).get("name") or "").strip())
                    for rel in rels
                    for c in rel.get("artist-credit", [])
                    if isinstance(c, dict)
                }
                distinct_in_rels.discard("")
                distinct_in_rels.discard("various artists")
                n_label_artists = len(distinct_in_rels)
            if n_label_artists > max_label_artists:
                log.info("skipping major label %s (%d artists > %d)", lname, n_label_artists, max_label_artists)
                continue
        labels_walked += 1
        label_peers = 0
        for rel in rels:
            rg_id = (rel.get("release-group") or {}).get("id")
            rtitle = (rel.get("title") or "").strip()
            for credit in rel.get("artist-credit", []):
                if not isinstance(credit, dict):
                    continue
                aname = (credit.get("name") or (credit.get("artist") or {}).get("name") or "").strip()
                na = norm_artist(aname)
                if not na or na == "various artists" or len(na) < 2:
                    continue
                graph_edges.append((na, "label", lkey, 1.0, "mb-label"))
                if rg_id:
                    graph_edges.append((na, "release_group", rg_id.lower(), 1.0, "mb-label"))
                if na in heard.heard_artists:
                    continue
                if na not in peer_artists:
                    # Note: `rtitle` is a MusicBrainz release/album title, NOT a track title.
                    peer_artists[na] = {"name": aname, "query": f"mb-label:{lname}",
                                        "titles": [], "releases": [rtitle] if rtitle else [], "label_key": lkey}
                    label_peers += 1
                    if label_peers >= max_peers_per_label:
                        break
                elif rtitle and len(peer_artists[na].get("releases", [])) < 5:
                    peer_artists[na].setdefault("releases", []).append(rtitle)
            if label_peers >= max_peers_per_label:
                break
        # optional Discogs supplement for the same indie label
        if discogs is not None and label_peers < 10:
            for aname, _rtitle in discogs.label_artists(lname, limit=20):
                na = norm_artist(aname)
                if not na or na in heard.heard_artists or na in peer_artists:
                    continue
                graph_edges.append((na, "label", lkey, 1.0, "discogs"))
                peer_artists[na] = {"name": aname, "query": f"discogs-label:{lname}", "titles": [], "label_key": lkey}
        log.info("mb label %-28s releases=%4d new_peers=%d", lname[:28], total_rel, label_peers)

    if graph_edges:
        save_graph_edges(con, graph_edges)

    # D. resolve playable previews for discovered label/compilation peer artists (enforcing per-label cap!)
    out: list[dict] = []
    per_label_tracks: Counter[str] = Counter()
    for na, info in peer_artists.items():
        lk = info["label_key"]
        if per_label_tracks[lk] >= per_label_cap:
            continue
        picks = resolve_artist_tracks(
            http, cfg, heard, info["name"], bucket="deep_cut", query=info["query"],
            per_artist=per_artist, prefer_deep=True, exclude_heard_artists=True,
            target_titles=info["titles"],
        )
        # if underground MB peer isn't on Deezer/iTunes, emit concrete MB titles for yt-dlp full-track resolution
        if allow_unresolved and not picks and info["titles"]:
            import hashlib
            seen_t = set()
            for tt in info["titles"][:per_artist]:
                nt = norm_title(tt)
                if not nt or nt in seen_t or heard.heard(info["name"], tt):
                    continue
                seen_t.add(nt)
                sid = hashlib.sha1(f"{na}:{nt}".encode()).hexdigest()[:16]
                picks.append({
                    "source": "musicbrainz",
                    "source_id": f"mb:{sid}",
                    "bucket": "deep_cut",
                    "query": info["query"],
                    "artist": info["name"],
                    "title": tt,
                    "album": None,
                    "duration": None,
                    "link": None,
                    "preview_url": None,
                    "rank": 0,
                })
        for c in picks:
            if per_label_tracks[lk] >= per_label_cap:
                break
            out.append(c)
            per_label_tracks[lk] += 1

    stats = {
        "labels_discovered": len(discovered_labels),
        "labels_walked": labels_walked,
        "compilations_walked": comp_count,
        "peer_artists_found": len(peer_artists),
        "tracks_resolved": len(out),
        "graph_edges_saved": len(graph_edges),
    }
    return out, stats


def _select_stratified_ids(
    score_map: Counter[int],
    meta_map: dict[int, tuple[str, str, int, int]],
    max_total: int,
    max_per_parent: int,
) -> list[int]:
    """Select up to `max_total` artist IDs balanced across taste clusters with a strict per-parent cap."""
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for aid, _ in score_map.most_common():
        cid = meta_map[aid][3]
        by_cluster[cid].append(aid)
    cids = sorted(by_cluster.keys())
    ptrs = {cid: 0 for cid in cids}
    parent_cnt: Counter[str] = Counter()
    picked: list[int] = []
    seen: set[int] = set()
    # Pass 1: round-robin across clusters enforcing per-parent cap
    while len(picked) < max_total:
        progressed = False
        for cid in cids:
            arr = by_cluster[cid]
            while ptrs[cid] < len(arr):
                aid = arr[ptrs[cid]]
                ptrs[cid] += 1
                if aid in seen:
                    continue
                parent = norm_artist(meta_map[aid][1])
                if max_per_parent > 0 and parent_cnt[parent] >= max_per_parent:
                    continue
                seen.add(aid)
                parent_cnt[parent] += 1
                picked.append(aid)
                progressed = True
                break
            if len(picked) >= max_total:
                break
        if not progressed:
            break
    return picked


def harvest_two_hop_neighborhood(
    con, http: Http, cfg: Config, heard: HeardIndex,
    emb_dir: Path | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Stratified 2-hop related-artist walk across all user taste facets via Deezer /artist/{id}/related.

    hop-1: non-headliner scene peers (deep_cut), balanced across clusters with a per-seed cap.
    hop-2: adjacent outside-scene underground artists strictly absent from heard_artists (outside),
           balanced across clusters with a strict per-hop-1 cap so no single scene floods hop-2."""
    base = cfg.get("harvest.deezer_base")
    n_seeds = int(cfg.get("harvest.hop_seed_artists", 32))
    max_fans = int(cfg.get("harvest.max_artist_fans", 400_000))
    max_hop1 = int(cfg.get("harvest.max_hop1_artists", 55))
    max_hop2 = int(cfg.get("harvest.max_hop2_artists", 95))
    per_artist = int(cfg.get("harvest.graph_per_artist", 3))
    hop2_seeds = int(cfg.get("harvest.hop2_seed_count", max(30, min(max_hop1, 80))))
    max_hop1_per_seed = int(cfg.get("harvest.max_hop1_per_seed", 6))
    max_hop2_per_hop1 = int(cfg.get("harvest.max_hop2_per_hop1", 8))
    n_clusters = int(cfg.get("harvest.seed_clusters", 10))

    seeds = stratified_user_artists(con, emb_dir=emb_dir, limit=n_seeds, n_clusters=n_clusters)
    hop1_score: Counter[int] = Counter()
    hop1_meta: dict[int, tuple[str, str, int, int]] = {}  # id -> (name, seed_name, nb_fan, cluster_id)
    graph_edges: list[tuple[str, str, str, float, str]] = []

    for sname, sweight, cid in seeds:
        res = http.json(f"{base}/search/artist", q=sname, limit=5).get("data", [])
        na = norm_artist(sname)
        best = max(res, key=lambda a: fuzz.ratio(norm_artist(a["name"]), na), default=None)
        if not best or fuzz.ratio(norm_artist(best["name"]), na) < 88:
            continue
        rel = http.json(f"{base}/artist/{best['id']}/related", limit=25).get("data", [])
        for rank_i, a in enumerate(rel):
            aname = a.get("name") or ""
            fans = int(a.get("nb_fan") or 0)
            ana = norm_artist(aname)
            if not ana or len(ana) < 2:
                continue
            w = 1.0 / (1.0 + 0.08 * rank_i)
            graph_edges.append((na, "neighbor", ana, w, "deezer_rel"))
            graph_edges.append((ana, "neighbor", na, w, "deezer_rel"))
            if ana in heard.heard_artists or fans > max_fans:
                continue
            aid = int(a["id"])
            # compress seed weight with log1p(log1p) so top-playcount cluster cannot crush long-tail facets
            fan_pen = 1.0 / (1.0 + math.log1p(fans / 10_000.0))
            hop1_score[aid] += (1.0 + 0.35 * math.log1p(sweight)) * fan_pen
            hop1_meta.setdefault(aid, (aname, sname, fans, cid))

    top_hop1 = _select_stratified_ids(hop1_score, hop1_meta, max_total=max_hop1, max_per_parent=max_hop1_per_seed)
    hop1_names = {norm_artist(hop1_meta[aid][0]) for aid in top_hop1}

    # hop-1 deep underground scene peers
    deep_out: list[dict] = []
    for aid in top_hop1:
        aname, sname, _, _ = hop1_meta[aid]
        deep_out += resolve_artist_tracks(
            http, cfg, heard, aname, bucket="deep_cut", query=f"hop1:{sname}",
            per_artist=per_artist, deezer_id=aid, prefer_deep=True, exclude_heard_artists=True,
        )

    # hop-2 walk from top hop-1 peers -> outside-scene underground discovery
    hop2_score: Counter[int] = Counter()
    hop2_meta: dict[int, tuple[str, str, int, int]] = {}
    for aid in top_hop1[:hop2_seeds]:
        h1_name, _, _, cid = hop1_meta[aid]
        h1_na = norm_artist(h1_name)
        rel = http.json(f"{base}/artist/{aid}/related", limit=25).get("data", [])
        for rank_i, a in enumerate(rel):
            aname = a.get("name") or ""
            fans = int(a.get("nb_fan") or 0)
            ana = norm_artist(aname)
            if not ana or len(ana) < 2:
                continue
            w = 0.85 / (1.0 + 0.08 * rank_i)
            graph_edges.append((h1_na, "neighbor", ana, w, "deezer_rel"))
            graph_edges.append((ana, "neighbor", h1_na, w, "deezer_rel"))
            if ana in heard.heard_artists or ana in hop1_names or fans > max_fans:
                continue
            aid2 = int(a["id"])
            fan_pen = 1.0 / (1.0 + math.log1p(fans / 10_000.0))
            hop2_score[aid2] += fan_pen
            hop2_meta.setdefault(aid2, (aname, h1_name, fans, cid))

    if graph_edges:
        save_graph_edges(con, graph_edges)

    top_hop2 = _select_stratified_ids(hop2_score, hop2_meta, max_total=max_hop2, max_per_parent=max_hop2_per_hop1)
    out_out: list[dict] = []
    for aid in top_hop2:
        aname, h1_name, _, _ = hop2_meta[aid]
        out_out += resolve_artist_tracks(
            http, cfg, heard, aname, bucket="outside", query=f"hop2:{h1_name}",
            per_artist=per_artist, deezer_id=aid, prefer_deep=False, exclude_heard_artists=True,
        )

    stats = {
        "seeds_walked": len(seeds),
        "seed_clusters": len({cid for _, _, cid in seeds}),
        "hop1_artists": len(top_hop1),
        "hop1_tracks": len(deep_out),
        "hop2_artists": len(top_hop2),
        "hop2_tracks": len(out_out),
        "graph_edges_saved": len(graph_edges),
    }
    return deep_out, out_out, stats


def harvest_niche_tag_discovery(
    con, mb: MusicBrainzClient, http: Http, cfg: Config, heard: HeardIndex,
) -> tuple[list[dict], dict]:
    """discover outside-scene tracks using TF-IDF niche tags derived purely from the user's own DB."""
    base = cfg.get("harvest.deezer_base")
    n_tags = int(cfg.get("harvest.niche_tag_count", 12))
    per_tag = int(cfg.get("harvest.outside_per_tag", 28))
    artist_mbids = seed_artist_mbids_from_db(con, limit=20)
    tags = extract_niche_tags(con, mb, artist_mbids, limit=n_tags)
    log.info("derived %d TF-IDF niche tags from user library: %s", len(tags), tags)

    out: list[dict] = []
    seen_artists: set[str] = set()
    for tag in tags:
        picked: list[dict] = []
        artists_used: Counter[str] = Counter()
        # 1. Deezer playlist discovery for the data-derived niche tag
        pls = http.json(f"{base}/search/playlist", q=tag, limit=6).get("data", [])
        for pl in pls[:3]:
            for t in http.json(f"{base}/playlist/{pl['id']}/tracks", limit=80).get("data", []):
                c = _deezer_track(t, "outside", f"tag:{tag}")
                if not c:
                    continue
                arts = split_artists(c["artist"]) or [norm_artist(c["artist"])]
                if any(a in heard.heard_artists for a in arts) or heard.heard(c["artist"], c["title"]):
                    continue
                a0 = arts[0]
                if artists_used[a0] >= 2:
                    continue
                artists_used[a0] += 1
                seen_artists.add(a0)
                picked.append(c)
                if len(picked) >= per_tag:
                    break
            if len(picked) >= per_tag:
                break

        # 2. MusicBrainz artist-by-tag search for deeper underground coverage
        if len(picked) < per_tag:
            for a in mb.tag_artists(tag, limit=18):
                aname = (a.get("name") or "").strip()
                na = norm_artist(aname)
                if not na or na in heard.heard_artists or na in seen_artists:
                    continue
                seen_artists.add(na)
                picks = resolve_artist_tracks(
                    http, cfg, heard, aname, bucket="outside", query=f"mb-tag:{tag}",
                    per_artist=2, prefer_deep=True, exclude_heard_artists=True,
                )
                picked.extend(picks)
                if len(picked) >= per_tag:
                    break
        log.info("niche tag %-24s picked=%d", tag[:24], len(picked))
        out.extend(picked)

    return out, {"niche_tags": tags, "tracks_resolved": len(out)}


def harvest_graph(
    cfg: Config,
    http: Http | None = None,
    mb: MusicBrainzClient | None = None,
    discogs: DiscogsClient | None = None,
    include_slskd: bool = False,
    allow_unresolved: bool = False,
    transport: httpx.BaseTransport | None = None,
    mb_transport: httpx.BaseTransport | None = None,
) -> tuple[list[dict], dict]:
    """run the full genre-agnostic underground graph harvester and return (unique_candidates, stats)."""
    con = connect(cfg.path("paths.db"))
    ua = cfg.get("harvest.user_agent", "eigenrhythm/0.5 (+https://github.com/)")
    http = http or Http(ua, transport=transport)
    mb = mb or MusicBrainzClient(ua, base_url=cfg.get("harvest.musicbrainz_base", "https://musicbrainz.org/ws/2"),
                                 transport=mb_transport)
    if discogs is None:
        d_tok = cfg.read_secret("harvest.discogs_token_file")
        if d_tok:
            discogs = DiscogsClient(d_tok, ua)
    heard = HeardIndex(con)
    local_graph_stats = populate_local_graph_edges(con)

    # 1. MusicBrainz label & compilation co-appearance graph
    c_mb, st_mb = harvest_label_compilation_graph(
        con, mb, http, cfg, heard, discogs=discogs, allow_unresolved=allow_unresolved
    )

    # 2. 2-hop artist neighborhood graph (hop-1 deep_cut + hop-2 outside), stratified across taste facets
    emb_dir = cfg.path("paths.embeddings_dir") if cfg.get("paths.embeddings_dir") else None
    c_h1, c_h2, st_hop = harvest_two_hop_neighborhood(con, http, cfg, heard, emb_dir=emb_dir)

    # 3. TF-IDF niche-tag outside discovery
    c_tags, st_tags = harvest_niche_tag_discovery(con, mb, http, cfg, heard)

    # 4. Known-artist deep cuts (stratified across taste facets, capped per artist, least-popular first)
    top_known = [
        a for a, _, _ in stratified_user_artists(
            con, emb_dir=emb_dir, limit=int(cfg.get("harvest.deep_cut_artists", 50)),
            n_clusters=int(cfg.get("harvest.seed_clusters", 10)),
        )
    ]
    c_known = harvest_deep_cuts(http, cfg, heard, top_known)
    for c in c_known:
        c["query"] = f"deep:{c['query']}"

    # 5. Optional slskd peer-neighbor discovery
    c_slskd: list[dict] = []
    if include_slskd:
        from eigenrhythm.harvest.slskd_neighbors import harvest_slskd_neighbors
        c_slskd = harvest_slskd_neighbors(cfg, http=http, resolve_previews=True)

    con.close()

    # global deduplication + per-artist cap across all sources
    max_per_artist = int(cfg.get("harvest.global_max_per_artist", 4))
    seen: set[tuple[str, str]] = set()
    art_cnt: Counter[str] = Counter()
    uniq: list[dict] = []
    # prioritize underground graph peers before known-artist deep cuts so diversity is maximal
    for c in (c_mb + c_h1 + c_h2 + c_tags + c_slskd + c_known):
        na, nt = norm_artist(c["artist"]), norm_title(c["title"])
        if not na or not nt or (na, nt) in seen:
            continue
        if heard.heard(c["artist"], c["title"]):
            continue
        if art_cnt[na] >= max_per_artist:
            continue
        seen.add((na, nt))
        art_cnt[na] += 1
        uniq.append(c)

    stats = {
        "local_graph": local_graph_stats,
        "mb_graph": st_mb,
        "two_hop": st_hop,
        "niche_tags": st_tags,
        "known_deep_cuts": len(c_known),
        "slskd_neighbors": len(c_slskd),
        "unique_total": len(uniq),
        "unique_artists": len(art_cnt),
        "by_bucket": dict(Counter(c["bucket"] for c in uniq)),
    }
    return uniq, stats
