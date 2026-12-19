#!/usr/bin/env bash
# One-command strict 100% audio-inductive local eval runner for v2.3.1-polish (bench_p6 + ug1k).
#
# Ready to fire as soon as #632 pushes v2.3.1-polish checkpoints / 141.8k embeddings to HF.
# Safety rules (flowz13 gfx1151):
#   - Never sets expandable_segments:True, never invokes rocprofv3 or torch.compile.
#   - Opens data/library.db and corpus.sqlite strictly read-only via eval_v2_inductive.py.
#   - Writes outputs strictly under --out-dir (default: data/eval_v231_polish).
#
# Examples:
#   # Run from local checkpoints (auto-selects .venv-rocm on gfx1151, falls back to .venv CPU):
#   scripts/run_v231_local_eval.sh \
#     --stage1-ckpt /path/to/stage1_final.pt \
#     --stage2-ckpt /path/to/stage2_final.pt
#
#   # Pull pre-extracted embeddings/ckpts from HF cache first, then run bench_p6 + ug1k:
#   scripts/run_v231_local_eval.sh \
#     --hf-prefix v231_polish \
#     --p6-emb-npz /path/to/bench_p6_emb.npz \
#     --ug1k-emb-npz /path/to/ug1k_emb.npz \
#     --device cpu
#
#   # Verify exact resolved command without running:
#   scripts/run_v231_local_eval.sh --dry-run --device cpu
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN_REPO="/home/q/Development/Projects/music-discovery"

MODEL_NAME="encoder_v2_3_1_polish"
DATA_DIR=""
OUT_DIR=""
STAGE1_CKPT=""
STAGE2_CKPT=""
P6_EMB_NPZ=""
UG1K_EMB_NPZ=""
HF_REPO="hisamiii/eigenrhythm-cache"
HF_PREFIX=""
SUITES="bench_p6,ug1k"
LB_REGIMES="wave2,wave3"
DEVICE="auto"
SHORT_PAD_MODE="tile"
BATCH_SIZE="64"
NUM_WORKERS="4"
N_BOOT="200"
DRY_RUN="0"

usage() {
    sed -n '2,25p' "${BASH_SOURCE[0]}"
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-name) MODEL_NAME="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --stage1-ckpt) STAGE1_CKPT="$2"; shift 2 ;;
        --stage2-ckpt) STAGE2_CKPT="$2"; shift 2 ;;
        --p6-emb-npz) P6_EMB_NPZ="$2"; shift 2 ;;
        --ug1k-emb-npz) UG1K_EMB_NPZ="$2"; shift 2 ;;
        --hf-repo) HF_REPO="$2"; shift 2 ;;
        --hf-prefix) HF_PREFIX="$2"; shift 2 ;;
        --suites) SUITES="$2"; shift 2 ;;
        --lb-regimes) LB_REGIMES="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --short-pad-mode) SHORT_PAD_MODE="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --num-workers) NUM_WORKERS="$2"; shift 2 ;;
        --n-boot) N_BOOT="$2"; shift 2 ;;
        --dry-run) DRY_RUN="1"; shift ;;
        -h|--help) usage 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage 2 ;;
    esac
done

# Resolve data directory (worktrees reuse main repo data/ read-only)
if [[ -z "$DATA_DIR" ]]; then
    if [[ -d "$REPO_ROOT/data/bench_p6" ]]; then
        DATA_DIR="$REPO_ROOT/data"
    elif [[ -d "$MAIN_REPO/data/bench_p6" ]]; then
        DATA_DIR="$MAIN_REPO/data"
    else
        echo "ERROR: could not locate data/bench_p6 (pass --data-dir)" >&2
        exit 1
    fi
fi

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$DATA_DIR/eval_v231_polish"
fi

# Resolve venv + device safely (never use expandable_segments:True or torch.compile)
resolve_python() {
    local want="$1"
    local rocm_py=""
    local cpu_py=""
    if [[ -x "$REPO_ROOT/.venv-rocm/bin/python" ]]; then
        rocm_py="$REPO_ROOT/.venv-rocm/bin/python"
    elif [[ -x "$MAIN_REPO/.venv-rocm/bin/python" ]]; then
        rocm_py="$MAIN_REPO/.venv-rocm/bin/python"
    fi
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        cpu_py="$REPO_ROOT/.venv/bin/python"
    elif [[ -x "$MAIN_REPO/.venv/bin/python" ]]; then
        cpu_py="$MAIN_REPO/.venv/bin/python"
    fi

    if [[ "$want" == "cuda" ]]; then
        [[ -n "$rocm_py" ]] || { echo "ERROR: --device cuda requested but .venv-rocm not found" >&2; exit 1; }
        PYTHON_BIN="$rocm_py"
        EFF_DEVICE="cuda"
    elif [[ "$want" == "cpu" ]]; then
        [[ -n "$cpu_py" ]] || { echo "ERROR: --device cpu requested but .venv not found" >&2; exit 1; }
        PYTHON_BIN="$cpu_py"
        EFF_DEVICE="cpu"
    elif [[ "$want" == "auto" ]]; then
        if [[ -n "$rocm_py" ]]; then
            PYTHON_BIN="$rocm_py"
            EFF_DEVICE="cuda"
        elif [[ -n "$cpu_py" ]]; then
            PYTHON_BIN="$cpu_py"
            EFF_DEVICE="cpu"
        else
            echo "ERROR: no python venv found (.venv or .venv-rocm)" >&2
            exit 1
        fi
    else
        echo "ERROR: invalid --device '$want' (expected auto|cuda|cpu)" >&2
        exit 2
    fi
}

resolve_python "$DEVICE"

# Ensure unsafe ROCm allocator / compile flags are never inherited
unset PYTORCH_CUDA_ALLOC_CONF || true
unset PYTORCH_HIP_ALLOC_CONF || true
export TORCH_COMPILE_DISABLE=1

# Optional HF pull if --hf-prefix is supplied and local ckpts/embs are omitted
if [[ -n "$HF_PREFIX" ]]; then
    HF_DL_DIR="$OUT_DIR/hf_downloads"
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[dry-run] would download HF prefix '$HF_PREFIX' from '$HF_REPO' into '$HF_DL_DIR'"
    else
        mkdir -p "$HF_DL_DIR"
        "$PYTHON_BIN" - "$HF_REPO" "$HF_PREFIX" "$HF_DL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, prefix, dest = sys.argv[1], sys.argv[2].strip("/"), sys.argv[3]
path = snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    allow_patterns=[f"{prefix}/*"],
    local_dir=dest,
)
print(f"[hf-pull] downloaded {repo}:{prefix}/* -> {path}")
PY
        if [[ -z "$STAGE1_CKPT" && -f "$HF_DL_DIR/$HF_PREFIX/stage1_final.pt" ]]; then
            STAGE1_CKPT="$HF_DL_DIR/$HF_PREFIX/stage1_final.pt"
        fi
        if [[ -z "$STAGE2_CKPT" && -f "$HF_DL_DIR/$HF_PREFIX/stage2_final.pt" ]]; then
            STAGE2_CKPT="$HF_DL_DIR/$HF_PREFIX/stage2_final.pt"
        fi
        if [[ -z "$P6_EMB_NPZ" && -f "$HF_DL_DIR/$HF_PREFIX/bench_p6_emb.npz" ]]; then
            P6_EMB_NPZ="$HF_DL_DIR/$HF_PREFIX/bench_p6_emb.npz"
        fi
        if [[ -z "$UG1K_EMB_NPZ" && -f "$HF_DL_DIR/$HF_PREFIX/ug1k_emb.npz" ]]; then
            UG1K_EMB_NPZ="$HF_DL_DIR/$HF_PREFIX/ug1k_emb.npz"
        fi
    fi
fi

CMD=(
    "$PYTHON_BIN"
    "$REPO_ROOT/scripts/eval_v2_inductive.py"
    "--model-name" "$MODEL_NAME"
    "--data-dir" "$DATA_DIR"
    "--out-dir" "$OUT_DIR"
    "--short-pad-mode" "$SHORT_PAD_MODE"
    "--suites" "$SUITES"
    "--lb-regimes" "$LB_REGIMES"
    "--device" "$EFF_DEVICE"
    "--batch-size" "$BATCH_SIZE"
    "--num-workers" "$NUM_WORKERS"
    "--n-boot" "$N_BOOT"
    "--use-ema"
    "--strip-untrained-trajectory-delta"
)

[[ -n "$STAGE1_CKPT" ]] && CMD+=("--stage1-ckpt" "$STAGE1_CKPT")
[[ -n "$STAGE2_CKPT" ]] && CMD+=("--stage2-ckpt" "$STAGE2_CKPT")
[[ -n "$P6_EMB_NPZ" ]] && CMD+=("--p6-emb-npz" "$P6_EMB_NPZ")
[[ -n "$UG1K_EMB_NPZ" ]] && CMD+=("--ug1k-emb-npz" "$UG1K_EMB_NPZ")

if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] venv_python=$PYTHON_BIN"
    echo "[dry-run] device=$EFF_DEVICE"
    echo "[dry-run] data_dir=$DATA_DIR (read-only)"
    echo "[dry-run] out_dir=$OUT_DIR"
    echo "[dry-run] cmd: PYTHONPATH=$REPO_ROOT/src ${CMD[*]}"
    exit 0
fi

if [[ -z "$STAGE1_CKPT" && -z "$STAGE2_CKPT" && -z "$P6_EMB_NPZ" && -z "$UG1K_EMB_NPZ" ]]; then
    echo "ERROR: provide at least one of --stage1-ckpt, --stage2-ckpt, --p6-emb-npz, --ug1k-emb-npz, or --hf-prefix" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
echo "[eval-v231] starting strict 100% audio-inductive eval ($SUITES) on device=$EFF_DEVICE"
echo "[eval-v231] data_dir=$DATA_DIR out_dir=$OUT_DIR"
PYTHONPATH="$REPO_ROOT/src" exec "${CMD[@]}"
