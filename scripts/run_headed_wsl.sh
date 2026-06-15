#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${ISAAC_VENV_PATH:-$HOME/isaacsim6-env}"

cd "$PROJECT_DIR"
source "$VENV_PATH/bin/activate"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

python scripts/run_closed_loop_isaac.py \
  --headed \
  --window-width 960 \
  --window-height 540 \
  --camera-size 192 \
  "$@"

