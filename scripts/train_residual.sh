#!/usr/bin/env bash
# The residual policy: PPO corrects the classical guidance, whose reliability it starts from.
#   bash scripts/train_residual.sh OUT_DIR [WORKERS] [SEED] [NAV_SCALE_HI]
# The actor is frozen for the first steps while the critic learns the value of the guidance.
set -euo pipefail
OUT=$1; W=${2:-6}; SEED=${3:-0}; NAV=${4:-2.0}
cd "$(dirname "$0")/.."
./intouch.sh train --preset all --out "$OUT" --steps 2e7 --workers "$W" --envs 256 --rollout 64 --device cuda \
  --eval-every 2e6 --seed "$SEED" --log-std -2.3 --end-std 0.03 --lr 2e-4 --gamma 0.999 --no-curriculum --burn-in 3e6 \
  --config "{\"action\": {\"mode\": \"residual\"}, \"reward\": {\"lateral\": 0.1, \"centre\": 0.1}, \"nav\": {\"scale\": [1.0, $NAV]}}"
