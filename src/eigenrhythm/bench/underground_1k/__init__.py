"""Phase 7b Wide-Genre Multi-Genre Underground 1,000-User Discovery Benchmark (`bench_underground_1k`)."""

from __future__ import annotations

from pathlib import Path

DEFAULT_BENCH_DIR = Path("/home/q/Development/Projects/music-discovery/data/bench_underground_1k")

MACRO_GENRES: tuple[str, ...] = (
    "indie_shoegaze_postpunk",
    "hiphop_rap",
    "metal_punk_hardcore",
    "electronic_idm_dnb",
    "jazz_ambient_exp",
    "folk_psych_world",
)
