"""optional one-time bulk embedding on a colab gpu via the `colab` cli.

lifecycle (all inside try/finally so the vm is ALWAYS released):
  1. pack chunks into ~48 MB tar shards + manifest + encoders.py + text bank
  2. `colab new --gpu G4`, install `muq` + `omar-rq`, upload shards
  3. smoke-test both encoders on 4 items, then run the bulk job in the background (nohup) and poll
  4. download library.npz / candidates.npz / texts.npz into data/embeddings/
  5. finally: `colab stop --all`, then verify `colab sessions` shows nothing and `colab usage` reports
     0 active assignments; compute units spent are measured from the balance before/after.

daily upkeep never needs this: `mdisc embed-local` runs the same encoders.py on rocm / cpu."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from music_discovery.config import Config
from music_discovery.db import connect, set_meta

log = logging.getLogger(__name__)

REMOTE = "/content/mdisc"
ENV = {**os.environ, "COLUMNS": "200"}

# zero-shot text bank embedded once with the MuQ-MuLan text tower (explanations + offline vibe search)
TEXT_BANK = [
    "j-core", "hardcore techno", "happy hardcore", "speedcore", "frenchcore", "melodic frenchcore", "uk hardcore",
    "gabber", "hardstyle", "rawstyle", "drum and bass", "neurofunk", "liquid drum and bass", "jump up",
    "breakcore", "idm", "glitch", "acid trance", "uplifting trance", "psytrance", "complextro", "electro house",
    "dubstep", "riddim", "colour bass", "future bass", "chiptune", "8-bit video game music", "j-pop", "anime song",
    "vocaloid", "denpa", "eurobeat", "trance", "progressive house", "techno", "industrial", "ambient",
    "orchestral", "piano", "rock", "metal", "electronic rock", "touhou arrange", "rhythm game music",
    "aggressive", "euphoric", "melancholic", "dark", "happy", "energetic", "chill", "dreamy", "chaotic",
    "intense distorted kicks", "fast breakbeats", "supersaw leads", "female vocals", "male vocals",
    "chopped vocal samples", "heavy bass drops", "four on the floor", "high bpm", "slow tempo",
    "lush pads", "acid 303 bassline", "reese bass", "amen break", "cute kawaii", "epic cinematic",
    "a fast euphoric hardcore track with cute female vocals and supersaw leads",
    "a dark heavy neurofunk drum and bass track with reese bass",
    "a chaotic breakcore track with chopped amen breaks",
    "a melancholic piano driven electronic track",
    "an energetic rhythm game boss song",
    "a squelchy acid trance track with a 303 bassline",
    "a glitchy experimental idm track",
    "a hard-hitting frenchcore track with melodic leads",
]


def _colab(cfg: Config, *args: str, input: str | None = None, check: bool = True, timeout: int = 1800) -> str:
    cmd = [cfg.get("colab.bin", "colab"), *args]
    if args and args[0] == "exec":
        # `colab exec` fails after 30 s without kernel output by default (model downloads are silent)
        cmd += ["--timeout", str(timeout)]
    log.info("$ %s", " ".join(shlex.quote(a) for a in cmd))
    r = subprocess.run(cmd, input=input, capture_output=True, text=True, env=ENV, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args[:2])} failed ({r.returncode}): {out[-2000:]}")
    return out


def colab_balance(cfg: Config) -> tuple[float | None, int | None]:
    out = _colab(cfg, "usage", check=False, timeout=120)
    bal = re.search(r"balance:\s*([\d.]+)", out)
    act = re.search(r"Active assignments:\s*(\d+)", out)
    return (float(bal.group(1)) if bal else None, int(act.group(1)) if act else None)


def build_manifest(cfg: Config) -> dict[str, list[dict]]:
    con = connect(cfg.path("paths.db"))
    parts: dict[str, list[dict]] = {"library": [], "candidates": []}
    rows = con.execute("SELECT item_type, item_id, k, path FROM chunks ORDER BY item_type, item_id, k").fetchall()
    con.close()
    items: dict[tuple, list[str]] = {}
    for r in rows:
        items.setdefault((r["item_type"], r["item_id"]), []).append(Path(r["path"]).name)
    for (t, i), ch in items.items():
        if len(ch) == 3:
            parts["library" if t == "track" else "candidates"].append({"key": f"{t}:{i}", "chunks": ch})
    return parts


def pack_shards(cfg: Config, manifest: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.tar"):
        old.unlink()
    chunks_dir = cfg.path("paths.chunks_dir")
    limit = int(cfg.get("colab.shard_mb", 48)) * 1024 * 1024
    files = [c for part in manifest.values() for m in part for c in m["chunks"]]
    shards: list[Path] = []
    cur, size = None, 0
    for f in files:
        p = chunks_dir / f
        if cur is None or size + p.stat().st_size > limit:
            if cur:
                cur.close()
            path = out_dir / f"shard_{len(shards):03d}.tar"
            shards.append(path)
            cur, size = tarfile.open(path, "w"), 0
        cur.add(p, arcname=f)
        size += p.stat().st_size
    if cur:
        cur.close()
    return shards


def run_colab_embed(cfg: Config, smoke_only: bool = False) -> dict:
    stage = cfg.path("paths.data_dir") / "colab_upload"
    emb_dir = cfg.path("paths.embeddings_dir")
    emb_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(cfg)
    shards = pack_shards(cfg, manifest, stage)
    (stage / "manifest.json").write_text(json.dumps(manifest))
    smoke = {"smoke": manifest["library"][:2] + manifest["candidates"][:2]}
    (stage / "smoke.json").write_text(json.dumps(smoke))
    (stage / "texts.json").write_text(json.dumps(TEXT_BANK))
    enc_src = Path(__file__).with_name("encoders.py")
    total_mb = sum(s.stat().st_size for s in shards) / 1e6
    log.info("manifest: %d library + %d candidate items, %d shards (%.0f MB)", len(manifest["library"]),
             len(manifest["candidates"]), len(shards), total_mb)

    sess = cfg.get("colab.session", "mdisc-embed")
    gpu = cfg.get("colab.gpu", "G4")
    omar_id = cfg.get("encoders.omar_model")
    mulan_id = cfg.get("encoders.mulan_model")
    groups = json.dumps(cfg.get("encoders.omar_layer_groups"))
    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {"items_library": len(manifest["library"]), "items_candidates": len(manifest["candidates"]),
                    "upload_mb": round(total_mb, 1), "gpu": gpu, "omar_model": omar_id, "mulan_model": mulan_id}
    try:
        # capacity for a given accelerator is not guaranteed (HTTP 503): walk the fallback list
        gpus = [gpu] + [g for g in cfg.get("colab.gpu_fallbacks", ["H100", "A100", "L4"]) if g != gpu]
        last_err = None
        for g in gpus:
            try:
                _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=900)
                result["gpu"] = g
                break
            except RuntimeError as e:
                last_err = e
                log.warning("could not allocate %s: %s", g, str(e)[-300:])
                _colab(cfg, "stop", "--all", check=False, timeout=600)
        else:
            raise RuntimeError(f"no accelerator available: {last_err}")
        info = _colab(cfg, "exec", "-s", sess, input="!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
                      "import torch; print('torch', torch.__version__, torch.cuda.is_available())\n")
        log.info("vm: %s", info.strip()[-300:])
        result["vm"] = info.strip()[-200:]
        _colab(cfg, "exec", "-s", sess, input=f"!mkdir -p {REMOTE}/chunks {REMOTE}/out\n")
        for f in ("manifest.json", "smoke.json", "texts.json"):
            _colab(cfg, "upload", "-s", sess, str(stage / f), f"{REMOTE}/{f}")
        _colab(cfg, "upload", "-s", sess, str(enc_src), f"{REMOTE}/encoders.py")
        # dependency install runs while shards upload
        inst = _colab(cfg, "exec", "-s", sess, timeout=1800, input=(
            "!pip install -q muq 'omar-rq @ git+https://github.com/MTG/omar-rq' > /content/pip.log 2>&1; tail -3 /content/pip.log\n"
            "import importlib; [print(m, importlib.import_module(m).__name__) for m in ('muq','omar_rq')]\n"))
        log.info("install: %s", inst.strip()[-500:])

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
        _colab(cfg, "exec", "-s", sess, input=(
            f"!cd {REMOTE}/chunks && for f in {REMOTE}/shard_*.tar; do tar xf $f && rm $f; done; ls | wc -l\n"))
        enc = (f"python {REMOTE}/encoders.py --chunks {REMOTE}/chunks --omar {omar_id} --mulan {mulan_id} "
               f"--groups '{groups}'")
        smoke_out = _colab(cfg, "exec", "-s", sess, timeout=1800, input=(
            f"!cd {REMOTE} && {enc} --manifest {REMOTE}/smoke.json --out {REMOTE}/smoke --batch 12 2>&1 | tail -15\n"
            f"import numpy as np; d=np.load('{REMOTE}/smoke/smoke.npz'); "
            "print({k: d[k].shape for k in ('keys','omar','mulan')}, float(np.abs(d['omar']).mean()))\n"))
        log.info("smoke: %s", smoke_out.strip()[-800:])
        result["smoke"] = smoke_out.strip()[-400:]
        if "omar" not in smoke_out or "Error" in smoke_out.split("{'keys'")[0][-400:]:
            raise RuntimeError(f"smoke test failed: {smoke_out[-1500:]}")
        if smoke_only:
            return result
        _colab(cfg, "exec", "-s", sess, input=(
            f"import subprocess; subprocess.Popen({enc!r} + ' --manifest {REMOTE}/manifest.json --out {REMOTE}/out "
            f"--texts {REMOTE}/texts.json > {REMOTE}/log.txt 2>&1', shell=True, cwd='{REMOTE}', "
            "start_new_session=True); print('started')\n"))
        last = ""
        while True:
            time.sleep(30)
            out = _colab(cfg, "exec", "-s", sess, check=False, timeout=300,
                         input=f"print(open('{REMOTE}/log.txt').read()[-1500:])\n")
            tail = out.strip().splitlines()[-1] if out.strip() else ""
            if tail != last:
                log.info("remote: %s", tail)
                last = tail
            if "ALL DONE" in out:
                break
            if "Traceback" in out or "Error" in out.split("[encoders]")[-1]:
                raise RuntimeError(f"remote job failed: {out[-2000:]}")
            if time.time() - t0 > 3 * 3600:
                raise TimeoutError("bulk embedding exceeded 3 h")
        for f in ("library.npz", "candidates.npz", "texts.npz"):
            _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{f}", str(emb_dir / f), timeout=1800)
        result["remote_log_tail"] = last
    finally:
        stop = _colab(cfg, "stop", "--all", check=False, timeout=600)
        log.info("stop: %s", stop.strip()[-200:])
        sessions_out = _colab(cfg, "sessions", check=False, timeout=120)
        bal1, active = colab_balance(cfg)
        result.update({
            "wall_seconds": round(time.time() - t0),
            "sessions_after": sessions_out.strip()[-200:],
            "active_assignments_after": active,
            "cu_before": bal0, "cu_after": bal1,
            "cu_spent": round(bal0 - bal1, 2) if bal0 is not None and bal1 is not None else None,
        })
        con = connect(cfg.path("paths.db"))
        set_meta(con, "colab_last_run", json.dumps(result))
        con.close()
        (emb_dir / "colab_run.json").write_text(json.dumps(result, indent=2))
    return result
