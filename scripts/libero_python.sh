#!/usr/bin/env bash
# Run a Python script from this repo inside the lerobot-libero pixi environment.
#   scripts/libero_python.sh <script.py> [args...]
# GPU selection: set CUDA_VISIBLE_DEVICES before calling (defaults to 0).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIBERO_WS="${LIBERO_WS:-$HOME/lerobot-libero/libero_ws}"

script="$(realpath "$1")"
shift

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# Relative paths in the arguments are resolved against the caller's directory.
cd "$REPO"
exec pixi run --manifest-path "$LIBERO_WS/pixi.toml" python "$script" "$@"
