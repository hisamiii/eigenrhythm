"""optional one-time bulk embedding on a colab gpu via the `colab` cli.

lifecycle (all inside try/finally so the vm is ALWAYS released):
  1. check existing local embeddings/checkpoints so interrupted runs resume without losing work
  2. pack remaining chunks into ~48 MB tar shards (reusing existing shards when unchanged)
  3. `colab new --gpu L4`, install `muq` + `omar-rq`, upload shards
  4. single python invocation runs fp16 smoke verification (vs fp32), embeds text bank, then bulk-embeds
     with periodic atomic slice checkpoints (`ckpt_<part>_<idx>.npz`)
  5. poll loop downloads `texts.npz` and each `ckpt_*.npz` immediately as it finishes, validating finite arrays
  6. assemble & verify final `library.npz`, `candidates.npz`, `texts.npz` in `data/embeddings/`
  7. finally: `colab stop -s <sess>` on ONLY our explicitly named session (never `--all`, never
     unnamed `[?]` or other users' sessions on a shared account); verify our named session is gone
     and log CU spend.

daily upkeep never needs this: `mdisc embed-local` runs the same encoders.py on rocm / cpu."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eigenrhythm.config import Config
from eigenrhythm.db import connect, set_meta

log = logging.getLogger(__name__)

REMOTE = "/content"  # contents-api uploads need an existing parent dir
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


def _colab(
    cfg: Config,
    *args: str,
    input: str | None = None,
    check: bool = True,
    timeout: int = 1800,
    extra_env: dict[str, str] | None = None,
) -> str:
    cmd = [cfg.get("colab.bin", "colab"), *args]
    if args and args[0] == "exec":
        # `colab exec` fails after 30 s without kernel output by default (model downloads are silent)
        cmd += ["--timeout", str(timeout)]
    log.info("$ %s", " ".join(shlex.quote(a) for a in cmd))
    run_env = {**ENV, **extra_env} if extra_env else ENV
    r = subprocess.run(cmd, input=input, capture_output=True, text=True, env=run_env, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args[:2])} failed ({r.returncode}): {out[-2000:]}")
    return out


def _exec_retry(cfg: Config, sess: str, code: str, timeout: int = 120, tries: int = 4) -> str:
    """short kernel calls: a fresh vm's kernel sometimes never answers the first request, so time out
    quickly and retry instead of waiting (and paying) for half an hour."""
    err = None
    for attempt in range(tries):
        try:
            return _colab(cfg, "exec", "-s", sess, input=code, timeout=timeout)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            err = e
            log.warning("exec attempt %d failed: %s", attempt + 1, str(e)[-200:])
            time.sleep(10)
    raise RuntimeError(f"kernel unresponsive: {err}")


def colab_balance(cfg: Config) -> tuple[float | None, int | None]:
    out = _colab(cfg, "usage", check=False, timeout=120)
    bal = re.search(r"balance:\s*([\d.]+)", out)
    act = re.search(r"Active assignments:\s*(\d+)", out)
    return (float(bal.group(1)) if bal else None, int(act.group(1)) if act else None)


def _session_still_present(sessions_out: str, sess: str) -> bool:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", sessions_out)
    return bool(re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(sess)}(?![A-Za-z0-9_.-])", clean))


def stop_named_colab_session(cfg: Config, sess: str) -> tuple[str, float | None, int | None]:
    """stop ONLY our explicitly named colab session; never call `--all` or touch `[?]` / foreign sessions."""
    sess = (sess or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"refusing to stop invalid/empty colab session name: {sess!r}")
    sessions_out = ""
    bal, active = None, None
    for attempt in range(2):
        stop = _colab(cfg, "stop", "-s", sess, check=False, timeout=300)
        log.info("stop -s %s (try %d): %s", sess, attempt + 1, stop.strip()[-200:])
        sessions_out = _colab(cfg, "sessions", check=False, timeout=120)
        bal, active = colab_balance(cfg)
        if not _session_still_present(sessions_out, sess) or attempt == 1:
            return sessions_out, bal, active
        log.warning("colab session %s still listed; retrying stop -s %s in 5s", sess, sess)
        time.sleep(5)
    return sessions_out, bal, active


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


def _read_valid_emb_npz(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            if not {"keys", "omar", "mulan"}.issubset(d.files):
                return None
            keys = d["keys"].tolist()
            om = np.array(d["omar"])
            mu = np.array(d["mulan"])
            meta = str(d["meta"]) if "meta" in d.files else "{}"
        if len(keys) != om.shape[0] or len(keys) != mu.shape[0]:
            return None
        if len(keys) and not (np.isfinite(om).all() and np.isfinite(mu).all()):
            log.warning("non-finite values in %s; ignoring", path)
            return None
        return keys, om, mu, meta
    except Exception as e:  # noqa: BLE001
        log.warning("could not read %s (%s); ignoring", path, e)
        return None


def _valid_texts_npz(path: Path, expected_n: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            if not {"texts", "emb"}.issubset(d.files):
                return False
            emb = np.array(d["emb"])
            return len(d["texts"]) == expected_n and emb.shape[0] == expected_n and bool(np.isfinite(emb).all())
    except Exception:  # noqa: BLE001
        return False


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _collect_existing(emb_dir: Path, ckpt_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    found: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sources = [emb_dir / "library.npz", emb_dir / "candidates.npz"]
    if ckpt_dir.exists():
        sources += sorted(ckpt_dir.glob("*.npz"))
    for p in sources:
        res = _read_valid_emb_npz(p)
        if not res:
            continue
        keys, om, mu, _ = res
        for i, k in enumerate(keys):
            found[k] = (om[i], mu[i])
    return found


def _assemble_final(full_manifest: dict[str, list[dict]], emb_dir: Path, ckpt_dir: Path, meta: dict) -> dict[str, int]:
    found = _collect_existing(emb_dir, ckpt_dir)
    counts: dict[str, int] = {}
    for part, items in full_manifest.items():
        want = [m["key"] for m in items]
        missing = [k for k in want if k not in found]
        if missing:
            raise RuntimeError(f"{part} incomplete: missing {len(missing)}/{len(want)} items (e.g. {missing[:3]})")
        om = np.stack([found[k][0] for k in want]).astype(np.float16) if want else np.zeros((0, 3, 3, 1024), np.float16)
        mu = np.stack([found[k][1] for k in want]).astype(np.float16) if want else np.zeros((0, 3, 512), np.float16)
        if len(want) and not (np.isfinite(om).all() and np.isfinite(mu).all()):
            raise RuntimeError(f"assembled {part}.npz contains non-finite values")
        _save_npz_atomic(emb_dir / f"{part}.npz", keys=np.array(want), omar=om, mulan=mu,
                         meta=json.dumps({**meta, "part": part, "assembled_time": time.time()}))
        counts[part] = len(want)
    return counts


def pack_shards(cfg: Config, manifest: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [c for part in manifest.values() for m in part for c in m["chunks"]]
    # reuse existing shards if manifest.json matches the exact chunk list
    existing_man = out_dir / "manifest.json"
    existing_shards = sorted(out_dir.glob("shard_*.tar"))
    if existing_man.exists() and existing_shards:
        try:
            prev = json.loads(existing_man.read_text())
            prev_files = [c for part in prev.values() for m in part for c in m["chunks"]]
            if prev_files == files and all(s.stat().st_size > 0 for s in existing_shards):
                log.info("reusing %d existing shards in %s (%d chunks)", len(existing_shards), out_dir, len(files))
                return existing_shards
        except Exception:  # noqa: BLE001
            pass
    for old in existing_shards:
        old.unlink()
    chunks_dir = cfg.path("paths.chunks_dir")
    limit = int(cfg.get("colab.shard_mb", 48)) * 1024 * 1024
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


def run_colab_embed(cfg: Config, smoke_only: bool = False, batch: int | None = None, amp: str | None = None,
                    session: str | None = None) -> dict:
    stage = cfg.path("paths.data_dir") / "colab_upload"
    emb_dir = cfg.path("paths.embeddings_dir")
    ckpt_dir = emb_dir / "ckpt"
    emb_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    full_manifest = build_manifest(cfg)
    existing = _collect_existing(emb_dir, ckpt_dir)
    manifest = {part: [m for m in items if m["key"] not in existing] for part, items in full_manifest.items()}
    need_texts = not _valid_texts_npz(emb_dir / "texts.npz", len(TEXT_BANK))
    rem_total = sum(len(v) for v in manifest.values())
    omar_id = cfg.get("encoders.omar_model")
    mulan_id = cfg.get("encoders.mulan_model")
    groups = json.dumps(cfg.get("encoders.omar_layer_groups"))
    if rem_total == 0 and not need_texts and not smoke_only:
        log.info("all %d items + texts already embedded locally; assembling final npz files", len(existing))
        counts = _assemble_final(full_manifest, emb_dir, ckpt_dir, {"omar": omar_id, "mulan": mulan_id})
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return {"resumed_complete": True, "counts": counts}

    shards = pack_shards(cfg, manifest, stage)
    (stage / "manifest.json").write_text(json.dumps(manifest))
    smoke_items = (manifest["library"][:2] + manifest["candidates"][:2]) or (
        full_manifest["library"][:2] + full_manifest["candidates"][:2])
    (stage / "smoke.json").write_text(json.dumps({"smoke": smoke_items}))
    (stage / "texts.json").write_text(json.dumps(TEXT_BANK))
    enc_src = Path(__file__).with_name("encoders.py")
    total_mb = sum(s.stat().st_size for s in shards) / 1e6
    log.info("manifest: %d/%d library + %d/%d candidate items remaining, %d shards (%.0f MB)",
             len(manifest["library"]), len(full_manifest["library"]),
             len(manifest["candidates"]), len(full_manifest["candidates"]), len(shards), total_mb)

    sess = (session or cfg.get("colab.session", "mdisc-embed")).strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    gpu = cfg.get("colab.gpu", "L4")
    use_batch = int(batch or cfg.get("colab.batch", 96))
    use_amp = str(amp or cfg.get("colab.amp", "fp16"))
    ckpt_every = int(cfg.get("colab.ckpt_every", 500))
    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {"items_library": len(full_manifest["library"]),
                    "items_candidates": len(full_manifest["candidates"]),
                    "remaining_items": rem_total, "upload_mb": round(total_mb, 1),
                    "gpu": gpu, "batch": use_batch, "amp": use_amp,
                    "omar_model": omar_id, "mulan_model": mulan_id}
    try:
        # capacity for a given accelerator is not guaranteed (HTTP 503): walk the fallback list
        gpus = [gpu] + [g for g in cfg.get("colab.gpu_fallbacks", ["A100", "G4", "H100"]) if g != gpu]
        last_err = None
        allocated = False
        for rnd in range(int(cfg.get("colab.alloc_rounds", 1))):
            for g in gpus:
                try:
                    _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=900)
                    result["gpu"] = g
                    allocated = True
                    break
                except RuntimeError as e:
                    last_err = e
                    log.warning("round %d: could not allocate %s: %s", rnd + 1, g, str(e)[-160:])
                    stop_named_colab_session(cfg, sess)
            if allocated:
                break
        if not allocated:
            raise RuntimeError(f"no accelerator available: {last_err}")

        # single python invocation: loads both models once, verifies fp16 vs fp32 on smoke, embeds texts,
        # then bulk-embeds remaining items with atomic 500-item checkpoints written to /content/out.
        enc_args = [
            f"python {REMOTE}/encoders.py",
            f"--chunks {REMOTE}/chunks",
            f"--out {REMOTE}/out",
            f"--manifest {REMOTE}/manifest.json",
            f"--smoke {REMOTE}/smoke.json",
            f"--omar {omar_id}",
            f"--mulan {mulan_id}",
            f"--groups '{groups}'",
            f"--batch {use_batch}",
            f"--amp {use_amp}",
            f"--ckpt-every {ckpt_every}",
        ]
        if need_texts:
            enc_args.append(f"--texts {REMOTE}/texts.json")
        if smoke_only:
            enc_args.append("--smoke-only")
        enc_cmd = " ".join(enc_args)
        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/lock 2>/dev/null || exit 0   # idempotent: a retried launch never runs twice",
            f"cd {REMOTE}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            "pip install -q muq 'omar-rq @ git+https://github.com/MTG/omar-rq' > pip.log 2>&1 || { tail -30 pip.log; echo FAILED > status; exit 1; }",
            "python -c 'import muq, omar_rq; print(\"deps ok\")' || { echo FAILED > status; exit 1; }",
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            f"{enc_cmd} || {{ echo FAILED > status; exit 1; }}",
            "echo OK > status",
        ]) + "\n"
        (stage / "run.sh").write_text(script)
        for f in ("manifest.json", "smoke.json", "texts.json", "run.sh"):
            _colab(cfg, "upload", "-s", sess, str(stage / f), f"{REMOTE}/{f}", timeout=600)
        _colab(cfg, "upload", "-s", sess, str(enc_src), f"{REMOTE}/encoders.py", timeout=600)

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
        _exec_retry(cfg, sess, (
            f"import subprocess; subprocess.Popen(['bash', '{REMOTE}/run.sh'], stdout=open('{REMOTE}/log.txt', 'w'), "
            f"stderr=subprocess.STDOUT, cwd='{REMOTE}', start_new_session=True); print('started')\n"), timeout=90)

        last = ""
        logf = stage / "remote_log.txt"
        downloaded: set[str] = set()
        seen_log = False
        log_miss = 0

        run_tag = f"r{int(t0)}"

        def sync_outputs() -> None:
            out_ls = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
            clean_ls = re.sub(r"\x1b\[[0-9;]*m", "", out_ls)
            for fname in sorted(set(re.findall(r"(?<![.\w-])(?:texts|ckpt_[a-z]+_\d{4})\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = (emb_dir / fname) if fname == "texts.npz" else (ckpt_dir / f"{run_tag}_{fname}")
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=600)
                    ok = _valid_texts_npz(dst, len(TEXT_BANK)) if fname == "texts.npz" else (_read_valid_emb_npz(dst) is not None)
                    if ok:
                        downloaded.add(fname)
                        log.info("downloaded & verified %s -> %s", fname, dst)
                    else:
                        log.warning("downloaded %s failed validation, will retry", fname)
                        dst.unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    log.warning("download %s failed: %s", fname, str(e)[-200:])

        while True:
            time.sleep(15)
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
                        raise RuntimeError("colab VM reset detected (/content wiped); partial checkpoints saved locally")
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
                    raise RuntimeError(f"remote job failed: {text[-2500:]}")
                sync_outputs()
                break
            if time.time() - t0 > 3 * 3600:
                raise TimeoutError("bulk embedding exceeded 3 h")
        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        if not smoke_only:
            counts = _assemble_final(full_manifest, emb_dir, ckpt_dir,
                                     {"omar": omar_id, "mulan": mulan_id, "gpu": result["gpu"], "amp": use_amp})
            if not _valid_texts_npz(emb_dir / "texts.npz", len(TEXT_BANK)):
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/texts.npz", str(emb_dir / "texts.npz"), timeout=600)
                if not _valid_texts_npz(emb_dir / "texts.npz", len(TEXT_BANK)):
                    raise RuntimeError("texts.npz missing or invalid")
            result["assembled_counts"] = counts
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    finally:
        sessions_out, bal1, active = stop_named_colab_session(cfg, sess)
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
