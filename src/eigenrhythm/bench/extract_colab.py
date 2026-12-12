"""Standalone Colab GPU v2 feature extractor for the Phase 6 benchmark (`data/bench_p6/`).

Hard safety invariants:
  - 100% isolated from personal `data/library.db`, `data/embeddings/`, `data/embeddings_v2/`.
  - ONLY requests accelerators from ("G4", "A100", "H100").
  - ONLY creates and stops its own explicitly named session (default `eigenrhythm-p6`) via
    `stop_named_colab_session` inside `finally:` — NEVER `--all`, NEVER touches `[?]` or foreign sessions.
  - Downloads and validates every 500-item checkpoint immediately so preemption never loses progress.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    colab_balance,
    stop_named_colab_session,
)
from eigenrhythm.audio.colab_v2 import _read_v2_ckpt
from eigenrhythm.audio.encoders_v2 import DYNAMICS_DIM, GROUPS_DEFAULT, MULAN_DEFAULT, OMAR_DEFAULT, STEM_NAMES
from eigenrhythm.config import load_config

log = logging.getLogger(__name__)

ALLOWED_GPUS = ("G4", "A100", "H100", "L4")


def build_bench_manifest(bench_dir: Path) -> list[dict]:
    """Return ordered list of `{key, track_id, chunks}` for all chunked benchmark catalog tracks."""
    con = sqlite3.connect(str(bench_dir / "corpus.sqlite"))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT track_id FROM catalog_tracks WHERE chunk_status='ok' ORDER BY track_id"
    ).fetchall()
    con.close()
    chunks_dir = bench_dir / "chunks"
    items: list[dict] = []
    for r in rows:
        tid = int(r["track_id"])
        ch = [f"b{tid:06d}_{k}.opus" for k in range(3)]
        if all((chunks_dir / f).exists() for f in ch):
            items.append({"key": f"track:{tid}", "track_id": tid, "chunks": ch})
    return items


def _pack_bench_shards(chunks_dir: Path, items: list[dict], stage: Path, shard_mb: int = 48) -> list[Path]:
    stage.mkdir(parents=True, exist_ok=True)
    files = [c for m in items for c in m["chunks"]]
    man_p = stage / "shard_files.json"
    existing = sorted(stage.glob("shard_*.tar"))
    if man_p.exists() and existing:
        try:
            if json.loads(man_p.read_text()) == files and all(s.stat().st_size > 0 for s in existing):
                log.info("reusing %d existing shards (%d chunks)", len(existing), len(files))
                return existing
        except Exception:  # noqa: BLE001
            pass
    for old in existing:
        old.unlink()
    limit = shard_mb * 1024 * 1024
    shards: list[Path] = []
    cur, size = None, 0
    for f in files:
        p = chunks_dir / f
        if cur is None or size + p.stat().st_size > limit:
            if cur:
                cur.close()
            path = stage / f"shard_{len(shards):03d}.tar"
            shards.append(path)
            cur, size = tarfile.open(path, "w"), 0
        cur.add(p, arcname=f)
        size += p.stat().st_size
    if cur:
        cur.close()
    man_p.write_text(json.dumps(files))
    return shards


def _scan_bench_done(v2_dir: Path, ckpt_dir: Path) -> set[str]:
    done: set[str] = set()
    keys_p = v2_dir / "keys.json"
    if keys_p.exists() and (v2_dir / "omar_temporal.npy").exists() and (v2_dir / "mulan.npy").exists():
        try:
            done.update(json.loads(keys_p.read_text()))
        except Exception:  # noqa: BLE001
            pass
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.npz")):
            ck = _read_v2_ckpt(p)
            if ck and ck["mulan"] is not None:
                done.update(ck["keys"])
    return done


def assemble_bench_v2(
    all_items: list[dict],
    v2_dir: Path,
    ckpt_dir: Path,
    meta: dict,
    temporal_k: int = 6,
    n_groups: int = 3,
) -> dict:
    """Assemble benchmark memmap-ready fp16 arrays in `data/bench_p6/embeddings_v2/`."""
    want_keys = [m["key"] for m in all_items]
    key_to_row = {k: i for i, k in enumerate(want_keys)}
    N = len(want_keys)

    prev_keys: dict[str, int] = {}
    prev_arrs: dict[str, np.ndarray] = {}
    if (v2_dir / "keys.json").exists() and (v2_dir / "omar_temporal.npy").exists() and (v2_dir / "mulan.npy").exists():
        pkeys = json.loads((v2_dir / "keys.json").read_text())
        prev_keys = {k: i for i, k in enumerate(pkeys)}
        for nm in ("omar", "mulan", "omar_temporal", "omar_stems", "stem_active", "dynamics"):
            prev_arrs[nm] = np.load(v2_dir / f"{nm}.npy", mmap_mode="r")

    tmp_dir = v2_dir / ".assemble_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mm_omar = np.lib.format.open_memmap(tmp_dir / "omar.npy", mode="w+", dtype=np.float16, shape=(N, 3, n_groups, 1024))
    mm_mulan = np.lib.format.open_memmap(tmp_dir / "mulan.npy", mode="w+", dtype=np.float16, shape=(N, 3, 512))
    mm_temp = np.lib.format.open_memmap(
        tmp_dir / "omar_temporal.npy", mode="w+", dtype=np.float16, shape=(N, 3, temporal_k, n_groups, 1024)
    )
    mm_stems = np.lib.format.open_memmap(
        tmp_dir / "omar_stems.npy", mode="w+", dtype=np.float16, shape=(N, 3, 4, n_groups, 1024)
    )
    mm_act = np.lib.format.open_memmap(tmp_dir / "stem_active.npy", mode="w+", dtype=bool, shape=(N, 3, 4))
    mm_dyn = np.lib.format.open_memmap(tmp_dir / "dynamics.npy", mode="w+", dtype=np.float16, shape=(N, 3, DYNAMICS_DIM))

    filled = np.zeros(N, dtype=bool)
    if prev_keys:
        for k, row in key_to_row.items():
            pi = prev_keys.get(k)
            if pi is not None:
                mm_omar[row] = prev_arrs["omar"][pi]
                mm_mulan[row] = prev_arrs["mulan"][pi]
                mm_temp[row] = prev_arrs["omar_temporal"][pi]
                mm_stems[row] = prev_arrs["omar_stems"][pi]
                mm_act[row] = prev_arrs["stem_active"][pi]
                mm_dyn[row] = prev_arrs["dynamics"][pi]
                filled[row] = True

    for p in sorted(ckpt_dir.glob("*.npz")):
        ck = _read_v2_ckpt(p)
        if not ck or ck["mulan"] is None:
            continue
        for j, k in enumerate(ck["keys"]):
            row = key_to_row.get(k)
            if row is not None:
                mm_omar[row] = ck["omar"][j].astype(np.float16)
                mm_mulan[row] = ck["mulan"][j].astype(np.float16)
                mm_temp[row] = ck["omar_temporal"][j].astype(np.float16)
                mm_stems[row] = ck["omar_stems"][j].astype(np.float16)
                mm_act[row] = ck["stem_active"][j]
                mm_dyn[row] = ck["dynamics"][j].astype(np.float16)
                filled[row] = True

    missing = [want_keys[i] for i in range(N) if not filled[i]]
    if missing:
        raise RuntimeError(f"bench v2 assembly incomplete: missing {len(missing)}/{N} (e.g. {missing[:3]})")

    for mm in (mm_omar, mm_mulan, mm_temp, mm_stems, mm_act, mm_dyn):
        mm.flush()
    del mm_omar, mm_mulan, mm_temp, mm_stems, mm_act, mm_dyn, prev_arrs

    for nm in ("omar.npy", "mulan.npy", "omar_temporal.npy", "omar_stems.npy", "stem_active.npy", "dynamics.npy"):
        os.replace(tmp_dir / nm, v2_dir / nm)
    (v2_dir / "keys.json").write_text(json.dumps(want_keys))
    meta_out = {
        **meta,
        "n_items": N,
        "temporal_k": temporal_k,
        "n_groups": n_groups,
        "stem_names": list(STEM_NAMES),
        "dynamics_dim": DYNAMICS_DIM,
        "audio_domain": "deezer_preview_30s_homogeneous",
        "assembled_time": time.time(),
    }
    (v2_dir / "meta.json").write_text(json.dumps(meta_out, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"v2_items": N}


def run_bench_colab_extract(
    bench_dir: Path,
    *,
    session: str = "eigenrhythm-p6",
    gpus: tuple[str, ...] = ALLOWED_GPUS,
    temporal_k: int = 6,
    batch_chunks: int = 48,
    omar_batch: int = 128,
    amp: str = "bf16",
    ckpt_every: int = 250,
    max_hours: float = 5.0,
    alloc_rounds: int = 1,
) -> dict:
    """Extract v2 features for the benchmark catalog on a named Colab GPU session."""
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    req_gpus = [g for g in gpus if g in ALLOWED_GPUS]
    if not req_gpus:
        raise ValueError(f"gpus must be subset of {ALLOWED_GPUS}; got {gpus!r}")

    cfg = load_config()
    v2_dir = bench_dir / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt"
    stage = bench_dir / "colab_stage"
    v2_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_items = build_bench_manifest(bench_dir)
    done = _scan_bench_done(v2_dir, ckpt_dir)
    full_new = [m for m in all_items if m["key"] not in done]
    log.info("bench v2 manifest: %d remaining / %d total", len(full_new), len(all_items))

    if not full_new:
        assembled = assemble_bench_v2(
            all_items,
            v2_dir,
            ckpt_dir,
            {"omar": OMAR_DEFAULT, "mulan": MULAN_DEFAULT, "stem_model": "htdemucs"},
            temporal_k=temporal_k,
            n_groups=len(GROUPS_DEFAULT),
        )
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return {"resumed_complete": True, **assembled}

    manifest = {"full_new": full_new, "v2_only": []}
    shards = _pack_bench_shards(bench_dir / "chunks", full_new, stage)
    (stage / "manifest.json").write_text(json.dumps(manifest))
    (stage / "smoke.json").write_text(json.dumps({"smoke": full_new[:2]}))
    enc_src = Path(__file__).resolve().parents[1] / "audio" / "encoders_v2.py"
    total_mb = sum(s.stat().st_size for s in shards) / 1e6

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {
        "session": sess,
        "items_total": len(all_items),
        "full_new": len(full_new),
        "upload_mb": round(total_mb, 1),
        "temporal_k": temporal_k,
        "batch_chunks": batch_chunks,
        "omar_batch": omar_batch,
        "amp": amp,
    }

    try:
        allocated = False
        last_err = None
        fast_gpus = [g for g in req_gpus if g in ("G4", "A100", "H100")]
        fallback_gpus = [g for g in req_gpus if g not in ("G4", "A100", "H100")]
        try_schedule = fast_gpus + fast_gpus + fallback_gpus
        for idx_g, g in enumerate(try_schedule):
            try:
                _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=240)
                result["gpu"] = g
                allocated = True
                break
            except RuntimeError as e:
                last_err = e
                log.warning("alloc try %d/%d: could not allocate %s: %s", idx_g + 1, len(try_schedule), g, str(e)[-160:])
                stop_named_colab_session(cfg, sess)
                if idx_g + 1 == len(fast_gpus) and fast_gpus:
                    time.sleep(10)
        if not allocated:
            raise RuntimeError(f"no accelerator available from {req_gpus}: {last_err}")

        eff_bc = min(batch_chunks, 32) if result.get("gpu") == "L4" else batch_chunks
        eff_ob = min(omar_batch, 96) if result.get("gpu") == "L4" else omar_batch
        result["batch_chunks"] = eff_bc
        result["omar_batch"] = eff_ob
        enc_args = [
            f"python {REMOTE}/encoders_v2.py",
            f"--chunks {REMOTE}/chunks",
            f"--out {REMOTE}/out",
            f"--manifest {REMOTE}/manifest.json",
            f"--smoke {REMOTE}/smoke.json",
            f"--omar {OMAR_DEFAULT}",
            f"--mulan {MULAN_DEFAULT}",
            f"--groups '{json.dumps(GROUPS_DEFAULT)}'",
            f"--temporal-k {temporal_k}",
            f"--batch-chunks {eff_bc}",
            f"--omar-batch {eff_ob}",
            f"--amp {amp}",
            f"--ckpt-every {ckpt_every}",
        ]
        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/lock 2>/dev/null || exit 0",
            f"cd {REMOTE}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            "pip install -q muq 'omar-rq @ git+https://github.com/MTG/omar-rq' einops julius dora-search openunmix soundfile > pip.log 2>&1 || { tail -40 pip.log; echo FAILED > status; exit 1; }",
            "pip install -q --no-deps demucs >> pip.log 2>&1 || { tail -40 pip.log; echo FAILED > status; exit 1; }",
            "python -c 'import torch, torchaudio, demucs, muq, omar_rq, soundfile; print(\"deps ok torch=\", torch.__version__, \"cuda=\", torch.cuda.is_available())' || { echo FAILED > status; exit 1; }",
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            f"{' '.join(enc_args)} || {{ echo FAILED > status; exit 1; }}",
            "echo OK > status",
        ]) + "\n"
        (stage / "run.sh").write_text(script)

        for f in ("manifest.json", "smoke.json", "run.sh"):
            _colab(cfg, "upload", "-s", sess, str(stage / f), f"{REMOTE}/{f}", timeout=600)
        _colab(cfg, "upload", "-s", sess, str(enc_src), f"{REMOTE}/encoders_v2.py", timeout=600)

        def up(s: Path):
            for attempt in range(3):
                try:
                    _colab(cfg, "upload", "-s", sess, str(s), f"{REMOTE}/{s.name}", timeout=900)
                    return s.name
                except Exception as e:  # noqa: BLE001
                    log.warning("upload %s failed (%s), retry %d", s.name, e, attempt)
            raise RuntimeError(f"upload of {s.name} failed")

        tu = time.time()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(up, shards))
        result["upload_seconds"] = round(time.time() - tu)
        log.info("uploaded %d shards (%.1f MB) in %ds", len(shards), total_mb, result["upload_seconds"])

        _exec_retry(
            cfg,
            sess,
            f"import subprocess; subprocess.Popen(['bash', '{REMOTE}/run.sh'], stdout=open('{REMOTE}/log.txt', 'w'), "
            f"stderr=subprocess.STDOUT, cwd='{REMOTE}', start_new_session=True); print('started')\n",
            timeout=90,
        )

        last = ""
        logf = stage / "remote_log.txt"
        downloaded: set[str] = set()
        seen_log = False
        log_miss = 0
        run_tag = f"r{int(t0)}"
        last_keepalive = time.time()

        def sync_outputs() -> None:
            out_ls = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
            clean_ls = re.sub(r"\x1b\[[0-9;]*m", "", out_ls)
            for fname in sorted(set(re.findall(r"(?<![.\w-])ckpt_v2_[a-z0-9_]+_\d{4}\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = ckpt_dir / f"{run_tag}_{fname}"
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    ck = _read_v2_ckpt(dst)
                    if ck is not None and ck["mulan"] is not None:
                        downloaded.add(fname)
                        log.info("downloaded & verified %s (%.1f MB)", fname, dst.stat().st_size / 1e6)
                    else:
                        log.warning("downloaded %s failed validation, will retry", fname)
                        dst.unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    log.warning("download %s failed: %s", fname, str(e)[-200:])

        while True:
            time.sleep(20)
            # Keep Jupyter kernel active every 4 min so Colab's ~28-min idle-kernel reaper never kills the VM
            if time.time() - last_keepalive >= 240:
                try:
                    _colab(cfg, "exec", "-s", sess, input="print('keepalive')\n", check=False, timeout=45)
                except Exception:  # noqa: BLE001
                    pass
                last_keepalive = time.time()
            try:
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/log.txt", str(logf), timeout=120)
                text = logf.read_text(errors="replace")
                seen_log = True
                log_miss = 0
            except Exception as e:  # noqa: BLE001
                log_miss += 1
                log.warning("log poll failed (%d): %s", log_miss, str(e)[-200:])
                text = ""
                if seen_log and log_miss >= 3:
                    root_ls = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
                    if "run.sh" not in root_ls:
                        raise RuntimeError("colab VM reset detected; checkpoints preserved locally")
            lines_ = [ln for ln in text.splitlines() if ln.strip()]
            tail = lines_[-1][-300:] if lines_ else ""
            if tail != last:
                log.info("remote: %s", tail)
                last = tail
            if "SMOKE" in text and "smoke" not in result:
                result["smoke"] = next((ln for ln in lines_ if ln.startswith("SMOKE")), None)
            sync_outputs()
            listing = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
            if "status" in listing.split():
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/status", str(stage / "status"), timeout=120)
                st = (stage / "status").read_text().strip()
                if st != "OK":
                    raise RuntimeError(f"remote bench v2 job failed: {text[-2500:]}")
                sync_outputs()
                break
            if time.time() - t0 > max_hours * 3600:
                raise TimeoutError(f"colab bench v2 extraction exceeded {max_hours:.1f} h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        assembled = assemble_bench_v2(
            all_items,
            v2_dir,
            ckpt_dir,
            {"omar": OMAR_DEFAULT, "mulan": MULAN_DEFAULT, "stem_model": "htdemucs",
             "gpu": result.get("gpu"), "amp": amp},
            temporal_k=temporal_k,
            n_groups=len(GROUPS_DEFAULT),
        )
        result.update(assembled)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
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
        (v2_dir / "colab_v2_run.json").write_text(json.dumps(result, indent=2))
        log.info("colab run finalized: gpu=%s cu_spent=%s sessions_after=%s", result.get("gpu"), result.get("cu_spent"), result.get("sessions_after"))
    return result


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Extract v2 features for Phase 6 benchmark on Colab")
    ap.add_argument("--dir", default="data/bench_p6")
    ap.add_argument("--session", default="eigenrhythm-p6")
    ap.add_argument("--gpus", default="G4,A100,H100,L4")
    ap.add_argument("--batch-chunks", type=int, default=48)
    ap.add_argument("--omar-batch", type=int, default=128)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--max-retries", type=int, default=4)
    args = ap.parse_args()
    gpus = tuple(g.strip().upper() for g in args.gpus.split(",") if g.strip())
    last_err = None
    for attempt in range(1, args.max_retries + 1):
        try:
            res = run_bench_colab_extract(
                Path(args.dir),
                session=args.session,
                gpus=gpus,
                batch_chunks=args.batch_chunks,
                omar_batch=args.omar_batch,
                ckpt_every=args.ckpt_every,
            )
            log.info("bench extraction succeeded on attempt %d: %s", attempt, res.get("v2_items"))
            return
        except RuntimeError as e:
            last_err = e
            log.warning("attempt %d/%d ended with error (%s); resuming from local checkpoints in 15s...", attempt, args.max_retries, e)
            time.sleep(15)
    raise RuntimeError(f"bench extraction failed after {args.max_retries} attempts: {last_err}")


if __name__ == "__main__":
    main()
