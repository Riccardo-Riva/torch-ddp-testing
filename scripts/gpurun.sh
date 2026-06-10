#!/usr/bin/env bash
#
# gpurun.sh — run a Python script on THIS job's allocated GPUs, under srun + uv.
#
# Usage:
#     scripts/gpurun.sh <script.py> [args passed to the script ...]
#
# Examples:
#     scripts/gpurun.sh main.py
#     scripts/gpurun.sh scripts/train.py --epochs 5
#     NTASKS=1 scripts/gpurun.sh scripts/single_gpu_eval.py   # non-DDP, 1 process
#
# Why this exists
# ---------------
# In the VS Code interactive allocation (launched by launch_vs_gpu.sh) your
# shell is NOT confined to your GPUs: CUDA_VISIBLE_DEVICES is empty and torch
# sees all 8 cards on the node. Running `python script.py` directly would place
# work on whatever GPUs happen to be index 0,1 — i.e. other users' GPUs.
#
# `srun --overlap` creates a proper job step that SLURM binds to YOUR allocated
# GPUs (sets CUDA_VISIBLE_DEVICES correctly), and `--ntasks-per-node=<ngpus>`
# launches one rank per GPU, which Lightning's SLURMEnvironment picks up
# automatically. `--overlap` is required because the VS Code session already
# holds the job's primary step.
#
# The environment is provided by `uv run`, which auto-detects the project's uv
# configuration (pyproject.toml, uv.lock, .python-version, .venv) from the
# project root.
#
set -euo pipefail

# --- locate the project (this script lives in <project>/scripts/) -----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

UV="$(command -v uv || true)"
[[ -n "$UV" ]] || { echo "error: 'uv' not found in PATH." >&2; exit 1; }

# --- arguments --------------------------------------------------------------
if [[ $# -lt 1 ]]; then
    echo "usage: $(basename "$0") <script.py> [args...]" >&2
    exit 2
fi
TARGET="$1"; shift

# Resolve the target: accept "main.py", "scripts/main.py", or an absolute path.
if   [[ -f "$TARGET" ]]; then                 :
elif [[ -f "$SCRIPT_DIR/$TARGET" ]]; then     TARGET="$SCRIPT_DIR/$TARGET"
elif [[ -f "$PROJECT_ROOT/$TARGET" ]]; then   TARGET="$PROJECT_ROOT/$TARGET"
else
    echo "error: cannot find python script '$TARGET'" >&2
    exit 1
fi
TARGET="$(realpath "$TARGET")"

# --- must be inside a SLURM allocation --------------------------------------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "error: SLURM_JOB_ID is unset — not inside an allocation." >&2
    echo "       Run this from the VS Code session created by launch_vs_gpu.sh." >&2
    exit 1
fi

# --- how many GPUs did this job get? ----------------------------------------
NGPUS="$(scontrol show job "$SLURM_JOB_ID" | grep -oE 'gres/gpu=[0-9]+' | head -1 | cut -d= -f2 || true)"
if [[ -z "${NGPUS:-}" || "$NGPUS" -lt 1 ]]; then
    echo "error: could not determine allocated GPU count from scontrol." >&2
    exit 1
fi

# Tasks per node: defaults to one rank per GPU (DDP). Override with NTASKS=1 for
# a plain single-process script (it will still see all your GPUs).
NTASKS="${NTASKS:-$NGPUS}"

# Keep uv's cache off the quota-limited NFS home: default it to the project's
# filesystem (/storage3). Respect an existing UV_CACHE_DIR if the user set one.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_ROOT/.uv-cache}"

# NCCL on this node needs P2P disabled (P2P/CUMEM is broken here). Overridable.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

# Run uv from the project root so it auto-detects the project configuration.
cd "$PROJECT_ROOT"

# Sync the environment ONCE here (single process) so the parallel srun tasks
# don't race each other syncing the same venv. The tasks then use --no-sync.
echo ">> uv sync (cache: $UV_CACHE_DIR)"
"$UV" sync --quiet

echo ">> job $SLURM_JOB_ID | GPUs allocated: $NGPUS | tasks-per-node: $NTASKS"
echo ">> srun --overlap --ntasks-per-node=$NTASKS uv run --no-sync python $TARGET $*"
exec srun --overlap --ntasks-per-node="$NTASKS" \
    "$UV" run --no-sync python "$TARGET" "$@"
