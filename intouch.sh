#!/usr/bin/env bash
# ./intouch.sh test | train ... | eval ... | <script and arguments>
set -eo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-python3}"
cd "$ROOT"
case "${1:-}" in
  test) shift; exec "$PY" -m pytest "$@" ;;
  train) shift; exec "$PY" -m rocket_intouch.train "$@" ;;
  eval) shift; exec "$PY" -m rocket_intouch.evaluate "$@" ;;
  *) exec "$PY" "$@" ;;
esac
