"""Resumable single-pass Colab A100/H100/G4 driver for Stage 5B frontier extraction:
HTDemucs 4-stem separation + OMAR-RQ K=6 temporal sub-tokens + per-stem OMAR-RQ (skipping silent
stems) + 16-dim dynamics & stem balance + MuQ-MuLan for new/upgraded tracks.

Hard safety invariants:
  - ONLY requests accelerators from ["A100", "H100", "G4"] (NEVER T4).
  - ONLY stops our own explicitly named session (default "eigenrhythm-p5") via
    `stop_named_colab_session` in `finally:` (NEVER `--all`, NEVER touches `[?]` or foreign sessions).
  - Checkpoints every ~500 items downloaded to local disk immediately and validated for finiteness,
    so preemption never loses progress.
  - Assembles compact memmap-ready fp16 `.npy` arrays into `data/embeddings_v2/` while keeping legacy
    `data/embeddings/` intact and updated for full backward compatibility.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eigenrhythm.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    _read_valid_emb_npz,
    _save_npz_atomic,
    build_manifest,
    colab_balance,
    pack_shards,
    stop_named_colab_session,
)
from eigenrhythm.audio.encoders_v2 import DYNAMICS_DIM, STEM_NAMES
from eigenrhythm.config import Config
from eigenrhythm.db import connect, set_meta

log = logging.getLogger(__name__)

ALLOWED_GPUS = ("A100", "H100", "G4")


def _read_v2_ckpt(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            req = {"keys", "omar", "omar_temporal", "omar_stems", "stem_active", "dynamics"}
            if not req.issubset(d.files):
                return None
            keys = d["keys"].tolist()
            out = {
                "keys": keys,
                "omar": np.array(d["omar"]),
                "omar_temporal": np.array(d["omar_temporal"]),
                "omar_stems": np.array(d["omar_stems"]),
                "stem_active": np.array(d["stem_active"]),
                "dynamics": np.array(d["dynamics"]),
                "mulan": np.array(d["mulan"]) if "mulan" in d.files else None,
            }
        n = len(keys)
        if n == 0:
            return None
        for k in ("omar", "omar_temporal", "omar_stems", "dynamics", "mulan"):
            arr = out[k]
            if arr is not None:
                if arr.shape[0] != n or not np.isfinite(arr).all():
                    log.warning("invalid/non-finite %s in %s; ignoring", k, path)
                    return None
        if out["stem_active"].shape[0] != n:
            return None
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("could not read v2 ckpt %s: %s", path, e)
        return None


def _scan_existing_v2_keys(v2_dir: Path, ckpt_dir: Path) -> set[str]:
    done: set[str] = set()
    keys_p = v2_dir / "keys.json"
    if keys_p.exists() and (v2_dir / "omar_temporal.npy").exists() and (v2_dir / "omar_stems.npy").exists():
        try:
            done.update(json.loads(keys_p.read_text()))
        except Exception:  # noqa: BLE001
            pass
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.npz")):
            ck = _read_v2_ckpt(p)
            if ck:
                done.update(ck["keys"])
    return done


def _scan_legacy_mulan(emb_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {key: (omar, mulan)} already present in legacy data/embeddings/*.npz."""
    found: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in ("library.npz", "candidates.npz"):
        res = _read_valid_emb_npz(emb_dir / name)
        if res:
            keys, om, mu, _ = res
            for i, k in enumerate(keys):
                found[k] = (om[i], mu[i])
    for p in sorted(emb_dir.glob("local_*.npz")):
        res = _read_valid_emb_npz(p)
        if res:
            keys, om, mu, _ = res
            for i, k in enumerate(keys):
                found[k] = (om[i], mu[i])
    return found


def assemble_v2_store(
    full_manifest: dict[str, list[dict]],
    emb_dir: Path,
    v2_dir: Path,
    ckpt_dir: Path,
    meta: dict,
    temporal_k: int = 6,
    n_groups: int = 3,
) -> dict:
    """Assemble compact memmap-ready fp16 `.npy` files in `v2_dir` + update legacy `emb_dir` npz files
    streaming directly from disk checkpoints so RAM stays low."""
    want_lib = [m["key"] for m in full_manifest["library"]]
    want_cand = [m["key"] for m in full_manifest["candidates"]]
    want_all = want_lib + want_cand
    key_to_row = {k: i for i, k in enumerate(want_all)}
    N = len(want_all)

    # Pre-check existing v2 store (if extending an earlier assembled store)
    prev_keys: dict[str, int] = {}
    prev_arrays: dict[str, np.ndarray] = {}
    if (v2_dir / "keys.json").exists() and (v2_dir / "omar_temporal.npy").exists():
        pkeys = json.loads((v2_dir / "keys.json").read_text())
        prev_keys = {k: i for i, k in enumerate(pkeys)}
        for nm in ("omar_temporal", "omar_stems", "stem_active", "dynamics"):
            prev_arrays[nm] = np.load(v2_dir / f"{nm}.npy", mmap_mode="r")

    tmp_dir = v2_dir / ".assemble_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mm_temp = np.lib.format.open_memmap(
        tmp_dir / "omar_temporal.npy", mode="w+", dtype=np.float16, shape=(N, 3, temporal_k, n_groups, 1024)
    )
    mm_stems = np.lib.format.open_memmap(
        tmp_dir / "omar_stems.npy", mode="w+", dtype=np.float16, shape=(N, 3, 4, n_groups, 1024)
    )
    mm_act = np.lib.format.open_memmap(
        tmp_dir / "stem_active.npy", mode="w+", dtype=bool, shape=(N, 3, 4)
    )
    mm_dyn = np.lib.format.open_memmap(
        tmp_dir / "dynamics.npy", mode="w+", dtype=np.float16, shape=(N, 3, DYNAMICS_DIM)
    )

    filled = np.zeros(N, dtype=bool)
    # 1. Copy any previously assembled v2 rows
    if prev_keys:
        for k, row in key_to_row.items():
            pi = prev_keys.get(k)
            if pi is not None:
                mm_temp[row] = prev_arrays["omar_temporal"][pi]
                mm_stems[row] = prev_arrays["omar_stems"][pi]
                mm_act[row] = prev_arrays["stem_active"][pi]
                mm_dyn[row] = prev_arrays["dynamics"][pi]
                filled[row] = True

    # 2. Load legacy (omar, mulan) and overlay all v2 checkpoints (newer ckpts win!)
    legacy = _scan_legacy_mulan(emb_dir)
    for p in sorted(ckpt_dir.glob("*.npz")):
        ck = _read_v2_ckpt(p)
        if not ck:
            continue
        for j, k in enumerate(ck["keys"]):
            row = key_to_row.get(k)
            if row is not None:
                mm_temp[row] = ck["omar_temporal"][j]
                mm_stems[row] = ck["omar_stems"][j]
                mm_act[row] = ck["stem_active"][j]
                mm_dyn[row] = ck["dynamics"][j]
                filled[row] = True
            prev_om_mu = legacy.get(k)
            new_om = ck["omar"][j].astype(np.float16)
            if ck["mulan"] is not None:
                legacy[k] = (new_om, ck["mulan"][j].astype(np.float16))
            elif prev_om_mu is not None:
                legacy[k] = (new_om, prev_om_mu[1])

    missing_v2 = [want_all[i] for i in range(N) if not filled[i]]
    if missing_v2:
        raise RuntimeError(f"v2 assembly incomplete: missing {len(missing_v2)}/{N} items (e.g. {missing_v2[:3]})")

    mm_temp.flush()
    mm_stems.flush()
    mm_act.flush()
    mm_dyn.flush()
    del mm_temp, mm_stems, mm_act, mm_dyn, prev_arrays

    # Atomic replace into v2_dir
    for nm in ("omar_temporal.npy", "omar_stems.npy", "stem_active.npy", "dynamics.npy"):
        os.replace(tmp_dir / nm, v2_dir / nm)
    (v2_dir / "keys.json").write_text(json.dumps(want_all))
    meta_out = {
        **meta,
        "n_items": N,
        "n_library": len(want_lib),
        "n_candidates": len(want_cand),
        "temporal_k": temporal_k,
        "n_groups": n_groups,
        "stem_names": list(STEM_NAMES),
        "dynamics_dim": DYNAMICS_DIM,
        "assembled_time": time.time(),
    }
    (v2_dir / "meta.json").write_text(json.dumps(meta_out, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. Update legacy library.npz and candidates.npz so existing loaders/tests keep working seamlessly
    counts = {}
    for part, want in (("library", want_lib), ("candidates", want_cand)):
        miss_leg = [k for k in want if k not in legacy]
        if miss_leg:
            raise RuntimeError(f"legacy {part} missing {len(miss_leg)} items (e.g. {miss_leg[:3]})")
        om = np.stack([legacy[k][0] for k in want]).astype(np.float16) if want else np.zeros((0, 3, n_groups, 1024), np.float16)
        mu = np.stack([legacy[k][1] for k in want]).astype(np.float16) if want else np.zeros((0, 3, 512), np.float16)
        _save_npz_atomic(
            emb_dir / f"{part}.npz",
            keys=np.array(want),
            omar=om,
            mulan=mu,
            meta=json.dumps({**meta, "part": part, "v2_backed": True, "assembled_time": time.time()}),
        )
        counts[part] = len(want)
    return {"v2_items": N, "legacy_counts": counts}


def run_colab_v2_extract(
    cfg: Config,
    *,
    session: str = "eigenrhythm-p5",
    gpus: tuple[str, ...] = ALLOWED_GPUS,
    force_keys: set[str] | None = None,
    temporal_k: int = 6,
    batch_chunks: int = 48,
    omar_batch: int = 128,
    amp: str = "bf16",
    ckpt_every: int = 500,
    smoke_only: bool = False,
    alloc_rounds: int = 2,
    max_hours: float = 6.0,
) -> dict:
    """Run resumable single-pass 4-stem HTDemucs + OMAR-RQ temporal + dynamics + MuLan extraction on Colab."""
    sess = (session or "").strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")
    req_gpus = [g for g in gpus if g in ALLOWED_GPUS]
    if not req_gpus:
        raise ValueError(f"gpus must be subset of {ALLOWED_GPUS}; got {gpus!r}")

    data_dir = cfg.path("paths.data_dir")
    stage = data_dir / "colab_v2_upload"
    emb_dir = cfg.path("paths.embeddings_dir")
    v2_dir = data_dir / "embeddings_v2"
    ckpt_dir = v2_dir / "ckpt"
    emb_dir.mkdir(parents=True, exist_ok=True)
    v2_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    full_manifest = build_manifest(cfg)
    force_keys = set(force_keys or set())
    # Never re-extract keys already saved in ckpt_dir from this run (force_keys only invalidates older assembled store)
    done_assembled = _scan_existing_v2_keys(v2_dir, Path("/nonexistent")) - force_keys
    done_ckpt = _scan_existing_v2_keys(Path("/nonexistent"), ckpt_dir)
    done_v2 = done_assembled | done_ckpt
    legacy = _scan_legacy_mulan(emb_dir)

    all_items = full_manifest["library"] + full_manifest["candidates"]
    # Split remaining work: items missing valid legacy mulan (or force_keys upgraded to full 3x15s) need full pass;
    # existing items with valid legacy mulan only need HTDemucs + OMAR temporal/stems + dynamics!
    full_new = [m for m in all_items if (m["key"] not in done_v2) and (m["key"] not in legacy or m["key"] in force_keys)]
    v2_only = [m for m in all_items if (m["key"] not in done_v2) and (m["key"] in legacy) and (m["key"] not in force_keys)]
    manifest = {"full_new": full_new, "v2_only": v2_only}
    rem_total = len(full_new) + len(v2_only)

    omar_id = cfg.get("encoders.omar_model", "mtg-upf/omar-rq-multifeature-25hz-fsq")
    mulan_id = cfg.get("encoders.mulan_model", "OpenMuQ/MuQ-MuLan-large")
    groups = cfg.get("encoders.omar_layer_groups", [[0, 7], [8, 15], [16, 23]])

    if rem_total == 0 and not smoke_only:
        log.info("all %d items already extracted for v2; assembling final memmap store", len(all_items))
        assembled = assemble_v2_store(
            full_manifest, emb_dir, v2_dir, ckpt_dir,
            {"omar": omar_id, "mulan": mulan_id, "stem_model": "htdemucs"},
            temporal_k=temporal_k, n_groups=len(groups),
        )
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return {"resumed_complete": True, **assembled}

    shards = pack_shards(cfg, manifest, stage)
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "manifest.json").write_text(json.dumps(manifest))
    smoke_items = (full_new[:2] + v2_only[:2])[:2] or all_items[:2]
    (stage / "smoke.json").write_text(json.dumps({"smoke": smoke_items}))
    enc_src = Path(__file__).with_name("encoders_v2.py")
    total_mb = sum(s.stat().st_size for s in shards) / 1e6
    log.info(
        "v2 manifest: %d full_new + %d v2_only = %d/%d items remaining, %d shards (%.0f MB)",
        len(full_new), len(v2_only), rem_total, len(all_items), len(shards), total_mb,
    )

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {
        "session": sess,
        "items_total": len(all_items),
        "full_new": len(full_new),
        "v2_only": len(v2_only),
        "upload_mb": round(total_mb, 1),
        "temporal_k": temporal_k,
        "batch_chunks": batch_chunks,
        "omar_batch": omar_batch,
        "amp": amp,
    }
    try:
        allocated = False
        last_err = None
        for rnd in range(alloc_rounds):
            for g in req_gpus:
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
            raise RuntimeError(f"no accelerator available from {req_gpus}: {last_err}")

        enc_args = [
            f"python {REMOTE}/encoders_v2.py",
            f"--chunks {REMOTE}/chunks",
            f"--out {REMOTE}/out",
            f"--manifest {REMOTE}/manifest.json",
            f"--smoke {REMOTE}/smoke.json",
            f"--omar {omar_id}",
            f"--mulan {mulan_id}",
            f"--groups '{json.dumps(groups)}'",
            f"--temporal-k {temporal_k}",
            f"--batch-chunks {batch_chunks}",
            f"--omar-batch {omar_batch}",
            f"--amp {amp}",
            f"--ckpt-every {ckpt_every}",
        ]
        if smoke_only:
            enc_args.append("--smoke-only")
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

        _exec_retry(
            cfg, sess,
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

        def sync_outputs() -> None:
            out_ls = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
            clean_ls = re.sub(r"\x1b\[[0-9;]*m", "", out_ls)
            for fname in sorted(set(re.findall(r"(?<![.\w-])ckpt_v2_[a-z0-9_]+_\d{4}\.npz\b", clean_ls))):
                if fname in downloaded:
                    continue
                dst = ckpt_dir / f"{run_tag}_{fname}"
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    if _read_v2_ckpt(dst) is not None:
                        downloaded.add(fname)
                        log.info("downloaded & verified %s (%.1f MB)", fname, dst.stat().st_size / 1e6)
                    else:
                        log.warning("downloaded %s failed validation, will retry", fname)
                        dst.unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    log.warning("download %s failed: %s", fname, str(e)[-200:])

        while True:
            time.sleep(20)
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
                        raise RuntimeError("colab VM reset detected; downloaded checkpoints preserved locally")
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
                    raise RuntimeError(f"remote v2 job failed: {text[-2500:]}")
                sync_outputs()
                break
            if time.time() - t0 > max_hours * 3600:
                raise TimeoutError(f"colab v2 extraction exceeded {max_hours:.1f} h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_ckpts"] = len(downloaded)
        result["remote_log_tail"] = last
        if not smoke_only:
            assembled = assemble_v2_store(
                full_manifest, emb_dir, v2_dir, ckpt_dir,
                {"omar": omar_id, "mulan": mulan_id, "stem_model": "htdemucs",
                 "gpu": result.get("gpu"), "amp": amp},
                temporal_k=temporal_k, n_groups=len(groups),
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
        con = connect(cfg.path("paths.db"))
        set_meta(con, "colab_v2_last_run", json.dumps(result))
        con.close()
        (v2_dir / "colab_v2_run.json").write_text(json.dumps(result, indent=2))
    return result


def verify_v2_store(cfg: Config, expected_prev_keys: set[str] | None = None, chunk_rows: int = 1024) -> dict:
    """Verify data/embeddings_v2/ integrity: exact DB alignment, zero NaNs/Infs, and existing keys intact."""
    data_dir = cfg.path("paths.data_dir")
    emb_dir = cfg.path("paths.embeddings_dir")
    v2_dir = data_dir / "embeddings_v2"
    keys = json.loads((v2_dir / "keys.json").read_text())
    n = len(keys)
    key_set = set(keys)
    if len(key_set) != n:
        raise RuntimeError(f"duplicate keys in v2 store: {n} vs {len(key_set)} unique")

    # 1. Exact alignment with library.db chunks manifest
    manifest = build_manifest(cfg)
    want_lib = [m["key"] for m in manifest["library"]]
    want_cand = [m["key"] for m in manifest["candidates"]]
    want_all = want_lib + want_cand
    if keys != want_all:
        missing = len(set(want_all) - key_set)
        extra = len(key_set - set(want_all))
        raise RuntimeError(f"v2 keys mismatch with library.db chunks (missing={missing}, extra={extra})")

    # 2. Check existing keys intact
    if expected_prev_keys is not None:
        lost = expected_prev_keys - key_set
        if lost:
            raise RuntimeError(f"v2 merge lost {len(lost)} existing keys (e.g. {sorted(lost)[:3]})")

    # 3. Streaming finite + shape check across memmaps
    shapes: dict[str, list[int]] = {}
    for nm in ("omar_temporal", "omar_stems", "dynamics", "stem_active"):
        arr = np.load(v2_dir / f"{nm}.npy", mmap_mode="r")
        if arr.shape[0] != n:
            raise RuntimeError(f"{nm}.npy row count {arr.shape[0]} != {n}")
        shapes[nm] = list(arr.shape)
        if nm != "stem_active":
            for i0 in range(0, n, chunk_rows):
                block = arr[i0 : i0 + chunk_rows]
                if not np.isfinite(block).all():
                    raise RuntimeError(f"non-finite values in {nm}.npy rows {i0}:{i0 + len(block)}")

    # 4. Verify legacy library.npz / candidates.npz alignment
    leg_counts: dict[str, int] = {}
    for part, want in (("library", want_lib), ("candidates", want_cand)):
        res = _read_valid_emb_npz(emb_dir / f"{part}.npz")
        if res is None:
            raise RuntimeError(f"legacy {part}.npz missing or invalid")
        lkeys, _, _, _ = res
        if lkeys != want:
            raise RuntimeError(f"legacy {part}.npz keys mismatch ({len(lkeys)} vs {len(want)})")
        leg_counts[part] = len(lkeys)

    return {
        "ok": True,
        "n_items": n,
        "n_library": len(want_lib),
        "n_candidates": len(want_cand),
        "shapes": shapes,
        "legacy_counts": leg_counts,
        "prev_keys_intact": len(expected_prev_keys) if expected_prev_keys is not None else None,
    }
