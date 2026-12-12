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
import time
from collections import Counter, defaultdict

import httpx
from rapidfuzz import fuzz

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

    # dedup + filter heard
    ordered = sorted(pool, key=lambda c: c["rank"]) if prefer_deep else pool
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
                    peer_artists[na] = {"name": aname, "query": f"mb-label:{lname}",
                                        "titles": [rtitle] if rtitle else [], "label_key": lkey}
                    label_peers += 1
                    if label_peers >= max_peers_per_label:
                        break
                elif rtitle and len(peer_artists[na]["titles"]) < 5:
                    peer_artists[na]["titles"].append(rtitle)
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


def harvest_two_hop_neighborhood(
    con, http: Http, cfg: Config, heard: HeardIndex,
) -> tuple[list[dict], list[dict], dict]:
    """2-hop related-artist walk from top-played user artists via Deezer /artist/{id}/related.

    hop-1: non-headliner scene peers (deep_cut).
    hop-2: adjacent outside-scene underground artists strictly absent from heard_artists (outside)."""
    base = cfg.get("harvest.deezer_base")
    n_seeds = int(cfg.get("harvest.hop_seed_artists", 32))
    max_fans = int(cfg.get("harvest.max_artist_fans", 400_000))
    max_hop1 = int(cfg.get("harvest.max_hop1_artists", 55))
    max_hop2 = int(cfg.get("harvest.max_hop2_artists", 95))
    per_artist = int(cfg.get("harvest.graph_per_artist", 3))
    hop2_seeds = int(cfg.get("harvest.hop2_seed_count", max(30, min(max_hop1, 80))))

    seeds = ranked_user_artists(con, limit=n_seeds)
    hop1_score: Counter[int] = Counter()
    hop1_meta: dict[int, tuple[str, str, int]] = {}  # id -> (name, seed_name, nb_fan)
    graph_edges: list[tuple[str, str, str, float, str]] = []

    for sname, sweight in seeds:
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
            # prefer underground peers connected to multiple user seeds, mildly downweighting huge acts
            fan_pen = 1.0 / (1.0 + math.log1p(fans / 10_000.0))
            hop1_score[aid] += math.log1p(sweight) * fan_pen
            hop1_meta.setdefault(aid, (aname, sname, fans))

    top_hop1 = [aid for aid, _ in hop1_score.most_common(max_hop1)]
    hop1_names = {norm_artist(hop1_meta[aid][0]) for aid in top_hop1}

    # hop-1 deep underground scene peers
    deep_out: list[dict] = []
    for aid in top_hop1:
        aname, sname, _ = hop1_meta[aid]
        deep_out += resolve_artist_tracks(
            http, cfg, heard, aname, bucket="deep_cut", query=f"hop1:{sname}",
            per_artist=per_artist, deezer_id=aid, prefer_deep=True, exclude_heard_artists=True,
        )

    # hop-2 walk from top hop-1 peers -> outside-scene underground discovery
    hop2_score: Counter[int] = Counter()
    hop2_meta: dict[int, tuple[str, str, int]] = {}
    for aid in top_hop1[:hop2_seeds]:
        h1_name = hop1_meta[aid][0]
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
            hop2_meta.setdefault(aid2, (aname, h1_name, fans))

    if graph_edges:
        save_graph_edges(con, graph_edges)

    top_hop2 = [aid for aid, _ in hop2_score.most_common(max_hop2)]
    out_out: list[dict] = []
    for aid in top_hop2:
        aname, h1_name, _ = hop2_meta[aid]
        out_out += resolve_artist_tracks(
            http, cfg, heard, aname, bucket="outside", query=f"hop2:{h1_name}",
            per_artist=per_artist, deezer_id=aid, prefer_deep=False, exclude_heard_artists=True,
        )

    stats = {
        "seeds_walked": len(seeds),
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

    # 2. 2-hop artist neighborhood graph (hop-1 deep_cut + hop-2 outside)
    c_h1, c_h2, st_hop = harvest_two_hop_neighborhood(con, http, cfg, heard)

    # 3. TF-IDF niche-tag outside discovery
    c_tags, st_tags = harvest_niche_tag_discovery(con, mb, http, cfg, heard)

    # 4. Known-artist deep cuts (capped per artist, least-popular first)
    top_known = [a for a, _ in ranked_user_artists(con, limit=int(cfg.get("harvest.deep_cut_artists", 50)))]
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
