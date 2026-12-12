"""eigenrhythm command line. every subcommand reads config.toml (or --config / $EIGENRHYTHM_CONFIG)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from eigenrhythm.config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_init(cfg, args):
    from eigenrhythm.init_wizard import run_init
    _print(run_init(
        out_path=args.out,
        non_interactive=args.non_interactive,
        music_dir=args.music_dir,
        lastfm_user=args.lastfm_user,
        listenbrainz_user=args.listenbrainz_user,
        slskd_url=args.slskd_url,
        no_slskd=args.no_slskd,
        device=args.device,
        force=args.force,
    ))


def cmd_scan(cfg, args):
    from eigenrhythm.ingest.library import scan_library
    _print(scan_library(cfg, rehash=args.rehash))


def cmd_takeout(cfg, args):
    from eigenrhythm.ingest.takeout import import_takeout
    _print(import_takeout(cfg, args.path))


def cmd_lastfm(cfg, args):
    from eigenrhythm.ingest import lastfm
    if args.csv:
        _print(lastfm.import_csv(cfg, args.csv))
    else:
        _print(lastfm.sync_api(cfg, pages=args.pages))


def cmd_spotify(cfg, args):
    from eigenrhythm.ingest.spotify import import_spotify
    _print(import_spotify(cfg, args.path))


def cmd_listenbrainz(cfg, args):
    from eigenrhythm.ingest import listenbrainz
    if args.jsonl:
        _print(listenbrainz.import_jsonl(cfg, args.jsonl))
    else:
        _print(listenbrainz.sync_api(cfg, user=args.user, pages=args.pages))


def cmd_quodlibet(cfg, args):
    from eigenrhythm.ingest.quodlibet import import_quodlibet
    _print(import_quodlibet(cfg, args.path))


def cmd_match(cfg, args):
    from eigenrhythm.ingest.matching import run_matching
    _print(run_matching(cfg))


def cmd_chunks(cfg, args):
    from eigenrhythm.audio.chunks import pack_library
    _print(pack_library(cfg, limit=args.limit))


def cmd_harvest(cfg, args):
    if args.list:
        from eigenrhythm.ingest.lists import harvest_list
        _print(harvest_list(cfg, args.list, bucket=args.bucket, download=not args.no_download,
                            include_heard=args.include_heard))
        return
    from eigenrhythm.harvest.previews import harvest
    _print(harvest(cfg, download=not args.no_download, mode=args.mode, include_slskd=args.slskd_neighbors))


def cmd_harvest_history(cfg, args):
    from eigenrhythm.harvest.history import harvest_history
    _print(harvest_history(cfg, max_singles=args.max_singles))


def cmd_chunks_candidates(cfg, args):
    from eigenrhythm.audio.chunks import pack_candidates
    _print(pack_candidates(cfg))


def cmd_embed_local(cfg, args):
    from eigenrhythm.audio.embed import embed_local
    _print(embed_local(cfg, args.what))


def cmd_colab_embed(cfg, args):
    from eigenrhythm.audio.colab_bulk import run_colab_embed
    _print(run_colab_embed(cfg, smoke_only=args.smoke_only, batch=args.batch, amp=args.amp, session=args.session))


def cmd_finetune_dora(cfg, args):
    from eigenrhythm.audio.colab_dora import run_colab_dora
    mode_map = {
        "all": ("chrono", "artist", "prod"),
        "both": ("eval", "prod"),
        "chrono": ("chrono",),
        "artist": ("artist",),
        "eval": ("eval",),
        "prod": ("prod",),
    }
    modes = mode_map[args.mode]
    _print(run_colab_dora(
        cfg,
        session=args.session,
        gpu=args.gpu,
        modes=modes,
        top_layers=args.top_layers,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        epochs=args.epochs,
        lr=args.lr,
        lam_cos=args.lam_cos,
        lam_rel=args.lam_rel,
    ))


def cmd_daily(cfg, args):
    """daily upkeep, 100% local: rescan, re-match, chunk + embed new items, retrain, rescore."""
    from eigenrhythm.audio.chunks import pack_candidates, pack_library
    from eigenrhythm.audio.embed import embed_local
    from eigenrhythm.ingest import lastfm, listenbrainz
    from eigenrhythm.ingest.library import scan_library
    from eigenrhythm.ingest.matching import run_matching
    from eigenrhythm.model.recommend import write_demo_recommendations
    from eigenrhythm.model.train import train_production
    out = {
        "scan": scan_library(cfg),
        "lastfm": lastfm.sync_api(cfg),
        "listenbrainz": listenbrainz.sync_api(cfg),
        "match": run_matching(cfg),
    }
    if args.harvest:
        from eigenrhythm.harvest.previews import harvest
        out["harvest"] = harvest(cfg)
    out["chunks"] = [pack_library(cfg), pack_candidates(cfg)]
    out["embed"] = embed_local(cfg)
    out["train"] = train_production(cfg)
    out["picks"] = write_demo_recommendations(cfg)
    _print(out)


def cmd_train(cfg, args):
    from eigenrhythm.model.train import train_production
    _print(train_production(cfg))


def cmd_eval(cfg, args):
    from eigenrhythm.model.eval import run_eval
    _print(run_eval(cfg, out=args.out, dora_emb_dir=args.dora_dir,
                    dora_chrono_dir=args.dora_chrono_dir, dora_artist_dir=args.dora_artist_dir))


def cmd_find(cfg, args):
    from eigenrhythm.find import find_tracks
    _print(find_tracks(
        cfg,
        artist=args.artist,
        genre=args.genre,
        label=args.label,
        vibe=args.vibe,
        drums_like=args.drums_like,
        melody_like=args.melody_like,
        vocals_like=args.vocals_like,
        no_vocals=args.no_vocals,
        limit=args.limit,
        include_heard=args.include_heard,
    ))


def cmd_feed(cfg, args):
    from eigenrhythm.model.recommend import write_demo_recommendations
    _print(write_demo_recommendations(
        cfg, args.out, n=args.limit, use_session=args.session, session_weight=args.session_weight
    ))


def cmd_fetch(cfg, args):
    from eigenrhythm.fetch import fetch_picks
    _print(fetch_picks(cfg, limit=args.limit, bucket=args.bucket, max_retries=args.retries))


def cmd_sync_client(cfg, args):
    from eigenrhythm.sync_client import sync_picks
    token = Path(args.token_file).expanduser().read_text().strip() if args.token_file else None
    _print(sync_picks(args.url, args.dest, feeds=args.feeds, token=token, prune=not args.no_prune))


def cmd_quality(cfg, args):
    from eigenrhythm.audio.quality import check_file, scan_library_quality
    if args.library:
        _print(scan_library_quality(cfg))
        return
    for p in args.paths:
        _print(check_file(p, cfg).__dict__)


def cmd_serve(cfg, args):
    from eigenrhythm.server.app import serve
    serve(cfg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eigenrhythm", description=__doc__)
    ap.add_argument("--config", help="path to config.toml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create config.toml by auto-detecting library, exports, GPU/CPU, and slskd")
    p.add_argument("--out", default="config.toml")
    p.add_argument("--non-interactive", action="store_true")
    p.add_argument("--music-dir")
    p.add_argument("--lastfm-user")
    p.add_argument("--listenbrainz-user")
    p.add_argument("--slskd-url")
    p.add_argument("--no-slskd", action="store_true")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("scan", help="index the local library")
    p.add_argument("--rehash", action="store_true")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("takeout", help="import a google takeout watch-history.html")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_takeout)

    p = sub.add_parser("lastfm", help="import last.fm scrobbles (api or csv)")
    p.add_argument("--csv")
    p.add_argument("--pages", type=int, default=0, help="0 = all")
    p.set_defaults(fn=cmd_lastfm)

    p = sub.add_parser("spotify", help="import Spotify Extended Streaming History (file or folder)")
    p.add_argument("path")
    p.set_defaults(fn=cmd_spotify)

    p = sub.add_parser("listenbrainz", help="import ListenBrainz listens (public API by username or JSONL export)")
    p.add_argument("--user")
    p.add_argument("--jsonl")
    p.add_argument("--pages", type=int, default=0, help="0 = all")
    p.set_defaults(fn=cmd_listenbrainz)

    p = sub.add_parser("quodlibet", help="import local Quod Libet songs DB (plays, skips, ratings, MBIDs, labels)")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_quodlibet)

    p = sub.add_parser("match", help="match plays to tracks, compute ACT-R, sessions, hard negatives")
    p.set_defaults(fn=cmd_match)

    p = sub.add_parser("chunks", help="pack 3 structural 15 s opus chunks per track")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_chunks)

    p = sub.add_parser("harvest", help="harvest unheard candidates (underground graph or --list CSV)")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--mode", choices=["graph", "legacy"], default="graph")
    p.add_argument("--slskd-neighbors", action="store_true", help="also sample candidates from Soulseek taste-neighbor peers")
    p.add_argument("--list", help="import RYM / Discogs / generic CSV list through the audio resolver cascade")
    p.add_argument("--bucket", default="outside", help="bucket for --list imports (default: outside)")
    p.add_argument("--include-heard", action="store_true", help="keep already-heard entries when using --list")
    p.set_defaults(fn=cmd_harvest)

    p = sub.add_parser("harvest-history", help="previews for played songs that are not on disk (training)")
    p.add_argument("--max-singles", type=int)
    p.set_defaults(fn=cmd_harvest_history)

    p = sub.add_parser("chunks-candidates", help="pack 3 x 15 s chunks for every downloaded preview")
    p.set_defaults(fn=cmd_chunks_candidates)

    p = sub.add_parser("embed-local", help="embed new chunks/previews locally (daily upkeep)")
    p.add_argument("what", choices=["library", "candidates", "all"], default="all", nargs="?")
    p.set_defaults(fn=cmd_embed_local)

    p = sub.add_parser("colab-embed", help="optional one-time bulk embedding on a colab gpu (stops only its named session)")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--batch", type=int, help="sections per gpu batch (overrides colab.batch)")
    p.add_argument("--amp", choices=["fp16", "bf16", "fp32"], help="gpu autocast precision (overrides colab.amp)")
    p.add_argument("--session", help="explicit colab session name (overrides colab.session)")
    p.set_defaults(fn=cmd_colab_embed)

    p = sub.add_parser("finetune-dora", help="anchor-preserved cross-artist DoRA fine-tuning of OMAR-RQ on a named colab gpu session")
    p.add_argument("--session", help="explicit colab session name (default: dora.session = mdisc-dora)")
    p.add_argument("--gpu", help="preferred colab gpu (default: dora.gpu = L4)")
    p.add_argument("--mode", choices=["all", "both", "chrono", "artist", "eval", "prod"], default="all")
    p.add_argument("--top-layers", type=int)
    p.add_argument("--rank", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--lam-cos", type=float)
    p.add_argument("--lam-rel", type=float)
    p.set_defaults(fn=cmd_finetune_dora)

    p = sub.add_parser("daily", help="local daily upkeep: scan, match, chunk, embed new, retrain, rescore")
    p.add_argument("--harvest", action="store_true", help="also harvest fresh candidate previews")
    p.set_defaults(fn=cmd_daily)

    p = sub.add_parser("train", help="train the production 5-head ensemble on all history")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval", help="chronological + unseen-artist ablation")
    p.add_argument("--out", default="docs/EVAL.md")
    p.add_argument("--dora-dir", help="optional single leak-free DoRA embedding store directory")
    p.add_argument("--dora-chrono-dir", help="optional leak-free chrono DoRA store directory")
    p.add_argument("--dora-artist-dir", help="optional leak-free unseen-artist DoRA store directory")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("find", help="targeted discovery by --artist, --genre, --label, --vibe, or stem arithmetic")
    p.add_argument("--artist")
    p.add_argument("--genre")
    p.add_argument("--label")
    p.add_argument("--vibe")
    p.add_argument("--drums-like", help="zero-shot stem arithmetic: match drums stem of a reference track/artist")
    p.add_argument("--melody-like", help="zero-shot stem arithmetic: match melody/other stem of a reference track/artist")
    p.add_argument("--vocals-like", help="zero-shot stem arithmetic: match vocals stem of a reference track/artist")
    p.add_argument("--no-vocals", action="store_true", help="filter to instrumental / vocal-free tracks")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--include-heard", action="store_true")
    p.set_defaults(fn=cmd_find)

    for alias in ("feed", "picks", "recommend"):
        p = sub.add_parser(alias, help="generate ranked daily/deep-cuts/outside-scene feeds")
        p.add_argument("--out", default="data/demo_recommendations.json")
        p.add_argument("--limit", type=int, default=20)
        p.add_argument("--session", action="store_true", help="blend recent-session mood context into ranking")
        p.add_argument("--session-weight", type=float, default=0.35, help="weight of live session mood bonus")
        p.set_defaults(fn=cmd_feed)

    p = sub.add_parser("fetch", help="download top picks via slskd with automatic FFT transcode verification")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--bucket", choices=["deep_cut", "outside"])
    p.add_argument("--retries", type=int, default=3)
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("sync-client", help="pull picks + m3u8 over HTTP/HTTPS (zero-Syncthing Poweramp sync)")
    p.add_argument("--url", required=True, help="eigenrhythm server URL (e.g. http://127.0.0.1:8765)")
    p.add_argument("--dest", required=True, help="local destination folder for synced tracks & playlist")
    p.add_argument("--token-file", help="optional file containing bearer token")
    p.add_argument("--feeds", default="daily,deep-cuts,outside-scene")
    p.add_argument("--no-prune", action="store_true")
    p.set_defaults(fn=cmd_sync_client)

    p = sub.add_parser("quality", help="spectral transcode check")
    p.add_argument("paths", nargs="*")
    p.add_argument("--library", action="store_true", help="check every lossless file in the library")
    p.set_defaults(fn=cmd_quality)

    p = sub.add_parser("serve", help="run the eigenrhythm API + OpenSubsonic server")
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    args.fn(cfg, args)
    return 0


def main_deprecated(argv: list[str] | None = None) -> int:
    print("warning: `mdisc` is a deprecated alias; use `eigenrhythm` instead.", file=sys.stderr)
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
