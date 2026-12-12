"""Run the full 258-user Phase 6 evaluation & Step-3 ablation suite on a Colab GPU.

Uploads `data/bench_p6/embeddings_v2/` (~2 GB), `corpus.sqlite`, `non_audio_cache.npz`, and `src/`,
runs `eval_suite.py --device cuda --n-members 3 --epochs 16` with VRAM-resident fp16 tensors
(~10-15 min on G4/A100/H100/L4), downloads `results.json` immediately, and strictly stops ONLY
the named session (`-s eigenrhythm-p6`) in `finally:`.
"""

from __future__ import annotations

import json
import logging
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.config import load_config

log = logging.getLogger(__name__)


def _pack_eval_bundle(bench_dir: Path, stage: Path, chunk_mb: int = 48) -> list[Path]:
    """Pack code + metadata + embeddings_v2 into a single tar split into <= 48 MB parts (Colab Contents API limit)."""
    stage.mkdir(parents=True, exist_ok=True)
    for old in stage.glob("eval_part_*"):
        old.unlink()
    tar_p = stage / "eval_bundle.tar"
    tar_p.unlink(missing_ok=True)

    repo_root = Path(__file__).resolve().parents[3]
    with tarfile.open(tar_p, "w") as tf:
        src_dir = repo_root / "src" / "eigenrhythm"
        for p in sorted(src_dir.rglob("*.py")):
            tf.add(p, arcname=str(p.relative_to(repo_root)))
        for fn in ("corpus.sqlite", "non_audio_cache.npz"):
            fp = bench_dir / fn
            if fp.exists():
                tf.add(fp, arcname=f"bench_p6/{fn}")
        v2 = bench_dir / "embeddings_v2"
        for fn in (
            "keys.json", "meta.json", "dynamics.npy", "stem_active.npy",
            "mulan.npy", "omar.npy", "dynamicity_12d.npy", "omar_stems.npy", "omar_temporal.npy",
        ):
            fp = v2 / fn
            if fp.exists():
                tf.add(fp, arcname=f"bench_p6/embeddings_v2/{fn}")

    chunk_bytes = chunk_mb * 1024 * 1024
    parts: list[Path] = []
    with open(tar_p, "rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            p = stage / f"eval_part_{idx:03d}.bin"
            p.write_bytes(buf)
            parts.append(p)
            idx += 1
    tar_p.unlink(missing_ok=True)
    return parts


def run_eval_on_colab(
    bench_dir: Path,
    *,
    session: str = "eigenrhythm-p6",
    gpus: tuple[str, ...] = ("G4", "A100", "H100", "L4"),
    n_members: int = 3,
    epochs: int = 16,
) -> dict:
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")

    cfg = load_config()
    stage = bench_dir / "colab_eval_stage"
    shards = _pack_eval_bundle(bench_dir, stage)
    total_mb = sum(s.stat().st_size for s in shards) / 1e6
    log.info("packed eval bundle: %d shards (%.1f MB)", len(shards), total_mb)

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {"session": sess, "upload_mb": round(total_mb, 1), "n_members": n_members, "epochs": epochs}

    try:
        fast = [g for g in gpus if g in ("G4", "A100", "H100")]
        fb = [g for g in gpus if g not in ("G4", "A100", "H100")]
        schedule = fast + fb
        allocated = False
        last_err = None
        for g in schedule:
            try:
                _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=240)
                result["gpu"] = g
                allocated = True
                break
            except RuntimeError as e:
                last_err = e
                log.warning("could not allocate %s: %s", g, str(e)[-160:])
                stop_named_colab_session(cfg, sess)
        if not allocated:
            raise RuntimeError(f"no GPU available from {gpus}: {last_err}")

        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/eval_lock 2>/dev/null || exit 0",
            f"cd {REMOTE}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            f"cat {REMOTE}/eval_part_*.bin | tar xf - && rm -f {REMOTE}/eval_part_*.bin",
            "pip install -q rapidfuzz httpx > pip_eval.log 2>&1 || true",
            f"PYTHONPATH={REMOTE}/src python -m eigenrhythm.bench.eval_suite "
            f"--dir {REMOTE}/bench_p6 --device cuda --n-members {n_members} --epochs {epochs} "
            f"|| {{ echo FAILED > eval_status; exit 1; }}",
            "echo OK > eval_status",
        ]) + "\n"
        (stage / "run_eval.sh").write_text(script)
        _colab(cfg, "upload", "-s", sess, str(stage / "run_eval.sh"), f"{REMOTE}/run_eval.sh", timeout=300)

        def _up(s: Path):
            for attempt in range(3):
                try:
                    _colab(cfg, "upload", "-s", sess, str(s), f"{REMOTE}/{s.name}", timeout=1200)
                    return s.name
                except Exception as e:  # noqa: BLE001
                    log.warning("upload %s failed (%s), retry %d", s.name, e, attempt)
            raise RuntimeError(f"upload failed for {s.name}")

        tu = time.time()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(_up, shards))
        result["upload_seconds"] = round(time.time() - tu)
        log.info("uploaded %.1f MB in %ds", total_mb, result["upload_seconds"])

        _exec_retry(
            cfg,
            sess,
            f"import subprocess; subprocess.Popen(['bash', '{REMOTE}/run_eval.sh'], "
            f"stdout=open('{REMOTE}/eval_log.txt', 'w'), stderr=subprocess.STDOUT, "
            f"cwd='{REMOTE}', start_new_session=True); print('eval started')\n",
            timeout=90,
        )

        last_line = ""
        logf = stage / "eval_log.txt"
        last_ka = time.time()
        while True:
            time.sleep(20)
            if time.time() - last_ka >= 240:
                try:
                    _colab(cfg, "exec", "-s", sess, input="print('keepalive')\n", check=False, timeout=45)
                except Exception as e:  # noqa: BLE001
                    log.warning("keepalive ping skipped: %s", str(e)[-120:])
                last_ka = time.time()
            try:
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/eval_log.txt", str(logf), timeout=120)
                text = logf.read_text(errors="replace")
            except Exception:  # noqa: BLE001
                text = ""
            lines_ = [ln for ln in text.splitlines() if ln.strip()]
            tail = lines_[-1][-300:] if lines_ else ""
            if tail and tail != last_line:
                log.info("remote: %s", tail)
                last_line = tail
            try:
                listing = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
            except Exception:  # noqa: BLE001
                listing = ""
            if "eval_status" in listing.split():
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/eval_status", str(stage / "eval_status"), timeout=120)
                st = (stage / "eval_status").read_text().strip()
                if st != "OK":
                    raise RuntimeError(f"remote eval failed:\n{text[-3000:]}")
                break
            if time.time() - t0 > 3600 * 3:
                raise TimeoutError("remote eval exceeded 3h")

        # Download final results.json cleanly
        dst_res = bench_dir / "results.json"
        _colab(cfg, "download", "-s", sess, f"{REMOTE}/bench_p6/results.json", str(dst_res), timeout=300)
        assert dst_res.exists() and dst_res.stat().st_size > 1000, "downloaded results.json invalid"
        result["results_bytes"] = dst_res.stat().st_size
        shutil.rmtree(stage, ignore_errors=True)
    finally:
        sessions_out, bal1, active = stop_named_colab_session(cfg, sess)
        result.update({
            "wall_seconds": round(time.time() - t0),
            "sessions_after": sessions_out.strip()[-200:],
            "active_assignments_after": active,
            "cu_before": bal0,
            "cu_after": bal1,
            "cu_spent": round(bal0 - bal1, 2) if bal0 is not None and bal1 is not None else None,
        })
        (bench_dir / "colab_eval_run.json").write_text(json.dumps(result, indent=2))
        log.info("colab eval finalized: gpu=%s cu_spent=%s sessions_after=%s", result.get("gpu"), result.get("cu_spent"), result.get("sessions_after"))
    return result


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Run full Phase 6 eval suite on Colab GPU")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--session", default="eigenrhythm-p6")
    ap.add_argument("--n-members", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=16)
    args = ap.parse_args()
    run_eval_on_colab(Path(args.dir), session=args.session, n_members=args.n_members, epochs=args.epochs)


if __name__ == "__main__":
    main()
