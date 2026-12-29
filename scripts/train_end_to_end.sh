#!/usr/bin/env bash
# The end-to-end policy, the comparison for the residual one: from scratch, for the whole approach (15-800 m).
#   bash scripts/train_end_to_end.sh OUT_DIR [WORKERS] [SEED]
# Stage A learns to dock (curriculum from 20 m). Stage B fine-tunes the contact precision
# with the near-port reward terms switched on, and looks further ahead (a nitrogen budget
# overspent early only shows a thousand seconds later).
set -euo pipefail
OUT=$1; W=${2:-6}; SEED=${3:-0}
cd "$(dirname "$0")/.."
./intouch.sh train --preset all --out "$OUT/A" --steps 3.5e7 --workers "$W" --envs 256 --rollout 64 --device cuda \
  --eval-every 2.5e6 --seed "$SEED" --log-std -1.0 --end-std 0.1
./intouch.sh train --preset all --out "$OUT/B" --steps 2e7 --workers "$W" --envs 256 --rollout 64 --device cuda \
  --eval-every 1.5e6 --seed "$((SEED + 1))" --log-std -2.3 --end-std 0.04 --lr 1e-4 --gamma 0.999 --init "$OUT/A/last.pt" --no-curriculum \
  --config '{"reward": {"lateral": 0.1, "centre": 0.1}}'
