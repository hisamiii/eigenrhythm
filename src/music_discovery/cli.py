"""mdisc command line. every subcommand reads config.toml (or --config / $MDISC_CONFIG)."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from music_discovery.config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_scan(cfg, args):
    from music_discovery.ingest.library import scan_library
    _print(scan_library(cfg, rehash=args.rehash))


def cmd_takeout(cfg, args):
    from music_discovery.ingest.takeout import import_takeout
    _print(import_takeout(cfg, args.path))


def cmd_lastfm(cfg, args):
    from music_discovery.ingest import lastfm
    if args.csv:
        _print(lastfm.import_csv(cfg, args.csv))
    else:
        _print(lastfm.sync_api(cfg, pages=args.pages))


def cmd_quodlibet(cfg, args):
    from music_discovery.ingest.quodlibet import import_quodlibet
    _print(import_quodlibet(cfg, args.path))


def cmd_match(cfg, args):
    from music_discovery.ingest.matching import run_matching
    _print(run_matching(cfg))


def cmd_chunks(cfg, args):
    from music_discovery.audio.chunks import pack_library
    _print(pack_library(cfg, limit=args.limit))


def cmd_harvest(cfg, args):
    from music_discovery.harvest.previews import harvest
    _print(harvest(cfg, download=not args.no_download, mode=args.mode, include_slskd=args.slskd_neighbors))


def cmd_harvest_history(cfg, args):
    from music_discovery.harvest.history import harvest_history
    _print(harvest_history(cfg, max_singles=args.max_singles))


def cmd_chunks_candidates(cfg, args):
    from music_discovery.audio.chunks import pack_candidates
    _print(pack_candidates(cfg))


def cmd_embed_local(cfg, args):
    from music_discovery.audio.embed import embed_local
    _print(embed_local(cfg, args.what))


def cmd_colab_embed(cfg, args):
    from music_discovery.audio.colab_bulk import run_colab_embed
    _print(run_colab_embed(cfg, smoke_only=args.smoke_only, batch=args.batch, amp=args.amp, session=args.session))


def cmd_finetune_dora(cfg, args):
    from music_discovery.audio.colab_dora import run_colab_dora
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
    from music_discovery.audio.chunks import pack_candidates, pack_library
    from music_discovery.audio.embed import embed_local
    from music_discovery.ingest import lastfm
    from music_discovery.ingest.library import scan_library
    from music_discovery.ingest.matching import run_matching
    from music_discovery.model.recommend import write_demo_recommendations
    from music_discovery.model.train import train_production
    out = {"scan": scan_library(cfg), "lastfm": lastfm.sync_api(cfg), "match": run_matching(cfg)}
    if args.harvest:
        from music_discovery.harvest.previews import harvest
        out["harvest"] = harvest(cfg)
    out["chunks"] = [pack_library(cfg), pack_candidates(cfg)]
    out["embed"] = embed_local(cfg)
    out["train"] = train_production(cfg)
    out["recommend"] = write_demo_recommendations(cfg)
    _print(out)


def cmd_train(cfg, args):
    from music_discovery.model.train import train_production
    _print(train_production(cfg))


def cmd_eval(cfg, args):
    from music_discovery.model.eval import run_eval
    _print(run_eval(cfg, out=args.out, dora_emb_dir=args.dora_dir,
                    dora_chrono_dir=args.dora_chrono_dir, dora_artist_dir=args.dora_artist_dir))


def cmd_recommend(cfg, args):
    from music_discovery.model.recommend import write_demo_recommendations
    _print(write_demo_recommendations(cfg, args.out))


def cmd_quality(cfg, args):
    from music_discovery.audio.quality import check_file, scan_library_quality
    if args.library:
        _print(scan_library_quality(cfg))
        return
    for p in args.paths:
        _print(check_file(p, cfg).__dict__)


def cmd_serve(cfg, args):
    from music_discovery.server.app import serve
    serve(cfg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mdisc", description=__doc__)
    ap.add_argument("--config", help="path to config.toml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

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
    p = sub.add_parser("quodlibet", help="import local Quod Libet songs DB (plays, skips, ratings, MBIDs, labels)")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_quodlibet)
    p = sub.add_parser("match", help="match plays to tracks, compute ACT-R, sessions, hard negatives")
    p.set_defaults(fn=cmd_match)
    p = sub.add_parser("chunks", help="pack 3 structural 15 s opus chunks per track")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_chunks)
    p = sub.add_parser("harvest", help="harvest unheard 30 s previews via genre-agnostic underground graph")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--mode", choices=["graph", "legacy"], default="graph")
    p.add_argument("--slskd-neighbors", action="store_true", help="also sample candidates from Soulseek taste-neighbor peers")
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
    p = sub.add_parser("recommend", help="score candidates and write demo recommendations")
    p.add_argument("--out", default="data/demo_recommendations.json")
    p.set_defaults(fn=cmd_recommend)
    p = sub.add_parser("quality", help="spectral transcode check")
    p.add_argument("paths", nargs="*")
    p.add_argument("--library", action="store_true", help="check every lossless file in the library")
    p.set_defaults(fn=cmd_quality)
    p = sub.add_parser("serve", help="run the crate api")
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    args.fn(cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
