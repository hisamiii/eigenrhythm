"""anchor-preserved cross-artist DoRA fine-tuning of OMAR-RQ on a single named Colab GPU session.

CRITICAL SAFETY INVARIANT:
  on a shared Colab account, this module NEVER calls `colab stop --all` and NEVER touches any
  unnamed `[?]` or foreign session. it uses ONLY its own explicitly named session (default
  `mdisc-dora`) and in `try/finally` calls ONLY `stop_named_colab_session(cfg, sess)`.

ZERO EVAL LEAKAGE INVARIANT:
  the `eval` split is constructed with the exact chronological cutoff and unseen-artist holdout
  from `eval.py`: ZERO labels from held-out unseen artists and ZERO post-cutoff plays or Quod Libet
  counts enter `omar_dora_eval`. unlabeled background audio is used strictly for frozen-geometry
  preservation (zero test labels).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from music_discovery.audio.colab_bulk import (
    REMOTE,
    _colab,
    _exec_retry,
    _save_npz_atomic,
    build_manifest,
    colab_balance,
    pack_shards,
    stop_named_colab_session,
)
from music_discovery.config import Config
from music_discovery.db import connect, set_meta
from music_discovery.model.data import EmbeddingStore, build_universe, load_store, make_labels

log = logging.getLogger(__name__)


def _val_hash(artist: str, mod: int = 7) -> bool:
    return int(hashlib.md5(f"dora-val:{artist}".encode()).hexdigest(), 16) % mod == 0


def build_dora_splits(
    cfg: Config,
    store: EmbeddingStore,
    manifest: dict[str, list[dict]],
    modes: tuple[str, ...] = ("chrono", "artist", "prod"),
) -> dict[str, dict]:
    """assemble strictly leak-free `chrono`, `artist`, and full-data `prod` DoRA split metadata."""
    from music_discovery.model.eval import _hash_holdout

    uni = build_universe(cfg, store)
    local = [k for k, s in zip(uni.keys, uni.source) if s == 0]
    art_of = dict(zip(uni.keys, uni.artist))
    local_ts = sorted(t for k in local for t in uni.plays.get(k, []))
    frac = float(cfg.get("eval.test_fraction", 0.3))
    cutoff = int(local_ts[int(len(local_ts) * (1 - frac))])
    end = max(t for t, _ in uni.all_plays) + 1
    played_artists = sorted({art_of[k] for k in local})
    held_artists = {a for a in played_artists if _hash_holdout(a)}

    all_manifest_keys = [it["key"] for part in ("library", "candidates") for it in manifest.get(part, [])]
    all_key_set = set(all_manifest_keys)
    uni_all_art = dict(zip(uni.keys, uni.all_artists))
    splits: dict[str, dict] = {}

    def _pack_split(lab, *, cutoff_ts: int, excl: set[str], val_mod: int, include_unplayed_bg: bool = False) -> dict:
        if excl:
            for k, a in zip(lab.train_keys, lab.artist_names):
                assert a not in excl, f"leakage detected: held artist {a!r} in DoRA split!"
                assert not (uni_all_art.get(k, set()) & excl), f"leakage detected: credited held artist on {k}"
        keep_idx = [i for i, k in enumerate(lab.train_keys) if k in all_key_set]
        s_keys = [lab.train_keys[i] for i in keep_idx]
        s_int = [float(lab.intensity[i]) for i in keep_idx]
        s_sk = [float(lab.skip_penalty[i]) for i in keep_idx]
        s_art = [lab.artist_names[i] for i in keep_idx]
        s_src = [int(lab.source[i]) for i in keep_idx]
        train_arts = sorted(set(s_art))
        val_arts = [a for a in train_arts if _val_hash(a, mod=val_mod)]
        if len(val_arts) < 5:
            val_arts = train_arts[::val_mod]
        if excl:
            assert not (set(val_arts) & excl)
        s_key_set = set(s_keys)
        unlabeled = [k for k in all_manifest_keys if k not in s_key_set]
        if include_unplayed_bg or len(unlabeled) < 512:
            unlabeled = sorted(set(unlabeled + [k for k, y in zip(s_keys, s_int) if y == 0.0]))
        return {
            "keys": s_keys,
            "intensity": s_int,
            "skip_penalty": s_sk,
            "artist": s_art,
            "source": s_src,
            "val_artists": val_arts,
            "unlabeled_keys": unlabeled,
            "meta": {
                "cutoff_ts": cutoff_ts,
                "n_held_artists_excluded": len(excl),
                "n_train_items": len(s_keys),
                "n_positives": int(sum(1 for y in s_int if y > 0)),
                "n_skip_neg": int(sum(1 for s in s_sk if s > 0)),
                "n_ql_played": int((lab.ql_plays > 0).sum()),
                "n_ql_skips": int((lab.ql_skips > 0).sum()),
                "n_val_artists": len(val_arts),
                "n_unlabeled_bg": len(unlabeled),
            },
        }

    if "chrono" in modes:
        # STRICT CHRONO ZERO LEAKAGE: strictly < cutoff (2025-11-12), zero post-cutoff plays or QL counts
        lab_c = make_labels(
            cfg, uni, cutoff, exclude_artists=set(), include_feedback=False, include_quodlibet=True
        )
        splits["chrono"] = _pack_split(lab_c, cutoff_ts=cutoff, excl=set(), val_mod=7, include_unplayed_bg=True)

    if "artist" in modes:
        # STRICT UNSEEN-ARTIST ZERO LEAKAGE: removes all 111 held-out artists, keeps real QL skips on train artists!
        lab_a = make_labels(
            cfg, uni, end, exclude_artists=held_artists, include_feedback=False, include_quodlibet=True
        )
        splits["artist"] = _pack_split(lab_a, cutoff_ts=end, excl=held_artists, val_mod=7, include_unplayed_bg=True)

    if "eval" in modes:
        # combined strict chrono + artist holdout (backward compatibility)
        lab_e = make_labels(
            cfg, uni, cutoff, exclude_artists=held_artists, include_feedback=False, include_quodlibet=True
        )
        splits["eval"] = _pack_split(lab_e, cutoff_ts=cutoff, excl=held_artists, val_mod=7, include_unplayed_bg=True)

    if "prod" in modes:
        lab_p = make_labels(
            cfg, uni, end, exclude_artists=set(), include_feedback=True, include_quodlibet=True
        )
        splits["prod"] = _pack_split(lab_p, cutoff_ts=end, excl=set(), val_mod=10, include_unplayed_bg=True)

    return splits


def _merge_dora_with_frozen_mulan(
    dora_npz: Path,
    frozen_store: EmbeddingStore,
    out_npz: Path,
) -> int:
    """combine downloaded adapted OMAR-RQ embeddings with existing frozen MuQ-MuLan embeddings."""
    with np.load(dora_npz, allow_pickle=False) as d:
        keys = d["keys"].tolist()
        omar = np.array(d["omar"], dtype=np.float16)
        meta = str(d["meta"]) if "meta" in d.files else "{}"
    if len(keys) and not np.isfinite(omar).all():
        raise RuntimeError(f"non-finite DoRA OMAR embeddings in {dora_npz}")
    missing = [k for k in keys if not frozen_store.has(k)]
    if missing:
        raise RuntimeError(f"frozen store missing {len(missing)} keys (e.g. {missing[:3]})")
    rows = frozen_store.rows(keys)
    mulan = frozen_store.mulan[rows].astype(np.float16)
    _save_npz_atomic(out_npz, keys=np.array(keys), omar=omar, mulan=mulan, meta=meta)
    return len(keys)


def run_colab_dora(
    cfg: Config,
    *,
    session: str | None = None,
    gpu: str | None = None,
    modes: tuple[str, ...] = ("chrono", "artist", "prod"),
    top_layers: int | None = None,
    rank: int | None = None,
    alpha: float | None = None,
    dropout: float | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    lam_cos: float | None = None,
    lam_rel: float | None = None,
) -> dict:
    """train & extract anchor-preserved cross-artist OMAR-RQ DoRA on ONE named Colab GPU session."""
    sess = (session or cfg.get("dora.session", "mdisc-dora")).strip()
    if not sess or sess.startswith("-"):
        raise ValueError(f"invalid colab session name: {sess!r}")

    emb_dir = cfg.path("paths.embeddings_dir")
    models_dir = cfg.path("paths.models_dir")
    stage = cfg.path("paths.data_dir") / "colab_dora_upload"
    dora_raw_dir = cfg.path("paths.data_dir") / "embeddings_dora"
    stage.mkdir(parents=True, exist_ok=True)
    dora_raw_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    frozen_store = load_store(emb_dir)
    full_manifest = build_manifest(cfg)
    # filter manifest to items present in frozen_store so mulan merges 1:1 cleanly
    manifest = {
        part: [m for m in items if frozen_store.has(m["key"])]
        for part, items in full_manifest.items()
    }
    splits = build_dora_splits(cfg, frozen_store, manifest, modes=modes)
    log.info("prepared DoRA splits: %s", {k: v["meta"] for k, v in splits.items()})

    shards = pack_shards(cfg, manifest, stage)
    (stage / "manifest.json").write_text(json.dumps(manifest))
    (stage / "dora_splits.json").write_text(json.dumps(splits))
    total_mb = sum(s.stat().st_size for s in shards) / 1e6

    omar_id = cfg.get("encoders.omar_model")
    groups = json.dumps(cfg.get("encoders.omar_layer_groups"))
    use_top = int(top_layers or cfg.get("dora.top_layers", 8))
    use_rank = int(rank or cfg.get("dora.rank", 16))
    use_alpha = float(alpha or cfg.get("dora.alpha", 32.0))
    use_drop = float(dropout if dropout is not None else cfg.get("dora.dropout", 0.1))
    use_epochs = int(epochs or cfg.get("dora.epochs", 7))
    use_lr = float(lr or cfg.get("dora.lr", 1.5e-4))
    use_lcos = float(lam_cos if lam_cos is not None else cfg.get("dora.lam_cos", 0.8))
    use_lrel = float(lam_rel if lam_rel is not None else cfg.get("dora.lam_rel", 1.5))
    use_amp = str(cfg.get("dora.amp", "bf16"))

    pref_gpu = gpu or cfg.get("dora.gpu", "L4")
    gpus = [pref_gpu] + [g for g in cfg.get("dora.gpu_fallbacks", ["G4", "T4", "A100"]) if g != pref_gpu]

    dora_src = Path(__file__).resolve().parents[1] / "model" / "dora.py"
    enc_src = Path(__file__).with_name("encoders.py")
    rem_src = Path(__file__).with_name("dora_remote.py")

    bal0, _ = colab_balance(cfg)
    t0 = time.time()
    result: dict = {
        "session": sess,
        "modes": list(modes),
        "items_library": len(manifest["library"]),
        "items_candidates": len(manifest["candidates"]),
        "upload_mb": round(total_mb, 1),
        "hparams": {
            "top_layers": use_top, "rank": use_rank, "alpha": use_alpha, "dropout": use_drop,
            "epochs": use_epochs, "lr": use_lr, "lam_cos": use_lcos, "lam_rel": use_lrel, "amp": use_amp,
        },
        "splits_meta": {k: v["meta"] for k, v in splits.items()},
    }

    try:
        # fast 1-pass allocation across preferred GPU + fallbacks (no 10-min 503 retry loops)
        last_err = None
        allocated = False
        for g in gpus:
            try:
                _colab(cfg, "new", "-s", sess, "--gpu", g, timeout=300)
                result["gpu"] = g
                allocated = True
                break
            except RuntimeError as e:
                last_err = e
                log.warning("could not allocate %s on %s: %s", g, sess, str(e)[-180:])
                stop_named_colab_session(cfg, sess)
        if not allocated:
            raise RuntimeError(f"no accelerator available for {sess}: {last_err}")

        rem_cmd = " ".join([
            f"python {REMOTE}/dora_remote.py",
            f"--manifest {REMOTE}/manifest.json",
            f"--splits {REMOTE}/dora_splits.json",
            f"--chunks {REMOTE}/chunks",
            f"--out {REMOTE}/out",
            f"--omar {omar_id}",
            f"--groups '{groups}'",
            f"--top-layers {use_top}",
            f"--rank {use_rank}",
            f"--alpha {use_alpha}",
            f"--dropout {use_drop}",
            f"--epochs {use_epochs}",
            f"--lr {use_lr}",
            f"--lam-cos {use_lcos}",
            f"--lam-rel {use_lrel}",
            f"--amp {use_amp}",
        ])
        script = "\n".join([
            "#!/bin/bash",
            f"mkdir {REMOTE}/lock 2>/dev/null || exit 0",
            f"cd {REMOTE}",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            "pip install -q soundfile 'omar-rq @ git+https://github.com/MTG/omar-rq' > pip.log 2>&1 || { tail -30 pip.log; echo FAILED > status; exit 1; }",
            "python -c 'import omar_rq, soundfile; print(\"deps ok\")' || { echo FAILED > status; exit 1; }",
            f"mkdir -p chunks out && cd chunks && for f in {REMOTE}/shard_*.tar; do [ -e \"$f\" ] && tar xf \"$f\" && rm \"$f\"; done && cd {REMOTE}",
            "echo chunks: $(ls chunks | wc -l)",
            f"{rem_cmd} || {{ echo FAILED > status; exit 1; }}",
            "echo OK > status",
        ]) + "\n"
        (stage / "run_dora.sh").write_text(script)

        # upload code & metadata
        for local_p, rem_name in (
            (stage / "manifest.json", "manifest.json"),
            (stage / "dora_splits.json", "dora_splits.json"),
            (stage / "run_dora.sh", "run_dora.sh"),
            (dora_src, "dora.py"),
            (enc_src, "encoders.py"),
            (rem_src, "dora_remote.py"),
        ):
            _colab(cfg, "upload", "-s", sess, str(local_p), f"{REMOTE}/{rem_name}", timeout=600)

        def up_shard(s: Path) -> str:
            for attempt in range(3):
                try:
                    _colab(cfg, "upload", "-s", sess, str(s), f"{REMOTE}/{s.name}", timeout=900)
                    return s.name
                except Exception as e:  # noqa: BLE001
                    log.warning("upload %s failed (%s), retry %d", s.name, e, attempt + 1)
            raise RuntimeError(f"upload of {s.name} failed")

        tu = time.time()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(up_shard, shards))
        result["upload_seconds"] = round(time.time() - tu)
        log.info("uploaded %d shards (%.0f MB) in %ds", len(shards), total_mb, result["upload_seconds"])

        _exec_retry(
            cfg,
            sess,
            (f"import subprocess; subprocess.Popen(['bash', '{REMOTE}/run_dora.sh'], "
             f"stdout=open('{REMOTE}/log.txt', 'w'), stderr=subprocess.STDOUT, cwd='{REMOTE}', "
             f"start_new_session=True); print('started')\n"),
            timeout=90,
        )

        last_line = ""
        logf = stage / "remote_log.txt"
        downloaded: set[str] = set()
        seen_log = False
        log_miss = 0
        last_heartbeat = time.time()

        def sync_outputs() -> None:
            out_ls = _colab(cfg, "ls", "-s", sess, f"{REMOTE}/out", check=False, timeout=120)
            clean_ls = re.sub(r"\x1b\[[0-9;]*m", "", out_ls)
            pats = re.findall(
                r"(?<![.\w-])(?:omar_dora_[a-z]+\.pt|(?:library|candidates)_dora_[a-z]+\.npz|dora_summary\.json)\b",
                clean_ls,
            )
            for fname in sorted(set(pats)):
                if fname in downloaded:
                    continue
                if fname.endswith(".pt"):
                    dst = models_dir / fname
                elif fname.endswith(".json"):
                    dst = dora_raw_dir / fname
                else:
                    dst = dora_raw_dir / fname
                try:
                    _colab(cfg, "download", "-s", sess, f"{REMOTE}/out/{fname}", str(dst), timeout=900)
                    if dst.exists() and dst.stat().st_size > 0:
                        downloaded.add(fname)
                        log.info("downloaded %s (%.2f MB)", fname, dst.stat().st_size / 1e6)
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
                    if "run_dora.sh" not in root_ls:
                        raise RuntimeError("colab VM reset detected during DoRA run")
            lines_ = [ln for ln in text.splitlines() if ln.strip()]
            tail = lines_[-1][-300:] if lines_ else ""
            if tail != last_line:
                log.info("remote: %s", tail)
                last_line = tail
            sync_outputs()
            # keep Colab kernel active (T4 reaps idle kernels after ~20m if only Contents API is called)
            if time.time() - last_heartbeat >= 240:
                try:
                    _colab(cfg, "exec", "-s", sess, input="print('heartbeat')\n", check=False, timeout=45)
                except Exception:  # noqa: BLE001
                    pass
                last_heartbeat = time.time()
            listing = _colab(cfg, "ls", "-s", sess, REMOTE, check=False, timeout=120)
            if "status" in listing.split():
                _colab(cfg, "download", "-s", sess, f"{REMOTE}/status", str(stage / "status"), timeout=120)
                st = (stage / "status").read_text().strip()
                if st != "OK":
                    raise RuntimeError(f"remote DoRA job failed:\n{text[-3000:]}")
                sync_outputs()
                break
            if time.time() - t0 > 2 * 3600:
                raise TimeoutError("colab DoRA run exceeded 2 h")

        result["vm"] = lines_[0] if lines_ else None
        result["downloaded_files"] = sorted(downloaded)
        sum_p = dora_raw_dir / "dora_summary.json"
        if sum_p.exists():
            result["remote_summary"] = json.loads(sum_p.read_text())

        # assemble complete EmbeddingStore directories (adapted OMAR + frozen MuLan + texts.npz)
        assembled: dict[str, dict] = {}
        texts_src = emb_dir / "texts.npz"
        for mode in modes:
            store_dir = cfg.path("paths.data_dir") / f"embeddings_dora_{mode}"
            store_dir.mkdir(parents=True, exist_ok=True)
            cnts = {}
            for part in ("library", "candidates"):
                raw_p = dora_raw_dir / f"{part}_dora_{mode}.npz"
                if not raw_p.exists():
                    raise RuntimeError(f"missing downloaded {raw_p}")
                cnts[part] = _merge_dora_with_frozen_mulan(raw_p, frozen_store, store_dir / f"{part}.npz")
            if texts_src.exists():
                (store_dir / "texts.npz").write_bytes(texts_src.read_bytes())
            assembled[mode] = {"dir": str(store_dir), "counts": cnts, "adapter": str(models_dir / f"omar_dora_{mode}.pt")}
        result["assembled"] = assembled
    finally:
        # CRITICAL: stop ONLY our explicitly named session (never --all, never foreign [?] sessions!)
        sessions_out, bal1, active = stop_named_colab_session(cfg, sess)
        result.update({
            "wall_seconds": round(time.time() - t0),
            "sessions_after": sessions_out.strip()[-300:],
            "active_assignments_after": active,
            "cu_before": bal0,
            "cu_after": bal1,
            "cu_spent": round(bal0 - bal1, 2) if bal0 is not None and bal1 is not None else None,
        })
        con = connect(cfg.path("paths.db"))
        set_meta(con, "colab_dora_last_run", json.dumps(result))
        con.close()
        (dora_raw_dir / "colab_dora_run.json").write_text(json.dumps(result, indent=2))
    return result
