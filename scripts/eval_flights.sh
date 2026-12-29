#!/usr/bin/env bash
# The test set of the paper: seeds 101, 102, 103, which no training run or tuning has flown.
# Every learned arm takes its last checkpoint. Finished files are not run again.
#   bash scripts/eval_flights.sh laws|learned|nocap [PARALLEL] [EPISODES]
set -uo pipefail
ONLY=$1; P=${2:-7}; EP=${3:-128}
cd "$(dirname "$0")/.."
OUT=results/flights
mkdir -p "$OUT"
NOM='"propellant": [10000.0, 60000.0]'
nav() {  # SCALE
  python3 -c "import sys,json; k=float(sys.argv[1]); print(json.dumps({'p_floor': 0.02*k, 'p_slope': 0.002*k, 'v_floor': 0.001*k, 'v_slope': 0.00002*k, 'att_deg': 0.02*k, 'rate_deg': 0.002*k}))" "$1"
}
declare -A COND=(
  [nominal]="\"start\": {$NOM}"
  [heavy]='"start": {"propellant": [60000.0, 120000.0]}'
  [thruster_out]="\"start\": {$NOM}, \"dispersions\": {\"rcs_fail\": 1.0}"
  [nav_x0]="\"start\": {$NOM}, \"nav\": $(nav 0)"
  [nav_x05]="\"start\": {$NOM}, \"nav\": $(nav 0.5)"
  [nav_x2]="\"start\": {$NOM}, \"nav\": $(nav 2)"
  [nav_x3]="\"start\": {$NOM}, \"nav\": $(nav 3)"
  [full_physics]="\"start\": {$NOM}, \"fidelity\": \"full\""
)
law() {  # K_LAT A_BRAKE V_FAR DEADBAND DEADBAND_NEAR BEARING CAP
  echo "\"pilot\": {\"k_lat\": $1, \"deadband\": $4, \"deadband_near\": $5, \"bearing\": $6, \"deadband_cap\": $7}, \"guidance\": {\"a_brake\": $2, \"v_far\": $3, \"gate\": 14.0}"
}
get() { python3 -c "import json,sys; print(json.load(open('results/validation/final_law.json'))[sys.argv[1]][sys.argv[2]])" "$1" "$2"; }
K=$(get dcg k); A=$(get dcg a); V=$(get dcg v); D=$(get dcg d); N=$(get dcg n); C=$(get dcg c); CAP=$(get dcg cap)
FIXED=$(law "$(get fixed k)" "$(get fixed a)" "$(get fixed v)" "$(get fixed d)" "$(get fixed n)" 0.0 "$(get fixed cap)")
DCG=$(law "$K" "$A" "$V" "$D" "$N" "$C" "$CAP")
ABL_GAIN=$(law "$K" "$A" "$V" "$D" "$N" 0.0 "$CAP")
ABL_FAR=$(law "$K" "$A" "$V" 1.0 0.0 "$C" 1.0)
ABL_NEAR=$(law "$K" "$A" "$V" "$D" 0.0 "$C" "$CAP")
ABL_CAP=$(law "$K" "$A" "$V" "$D" "$N" "$C" 1.0)
ABL_UNIFORM=$(law "$K" "$A" "$V" 3.0 0.0 "$C" 1.0)
ABL_SPEED=$(law "$K" 0.003 0.5 "$D" "$N" "$C" "$CAP")
# No ceiling at all: zones above 1 refuse every demand. ABL_CAP keeps a ceiling of 1, which passes saturated demands.
ABL_NOCAP=$(law "$K" "$A" "$V" "$D" "$N" "$C" 100.0)
jobs_file=runs/eval_jobs_$ONLY.bin
: > "$jobs_file"
add() {  # PRESET COND ARM ARG EXTRA_CONFIG
  n=$EP; [ "$2" = full_physics ] && n=$((EP / 2))
  f="$OUT/$1__$2__$3.json"
  [ -s "$f" ] && return
  printf '%s\0%s\0%s\0%s\0' "$1" "$4" "$n" "{${COND[$2]}${5:+, $5}}|$f" >> "$jobs_file"
}
laws() {
  for preset in final corridor approach; do
    for c in nominal heavy thruster_out nav_x0 nav_x05 nav_x2 nav_x3 full_physics; do
      add "$preset" "$c" default "--baseline"
      add "$preset" "$c" fixed "--baseline" "$FIXED"
      add "$preset" "$c" dcg "--baseline" "$DCG"
    done
    add "$preset" nav_x0 abl_near "--baseline" "$ABL_NEAR"
    add "$preset" nav_x0 abl_uniform "--baseline" "$ABL_UNIFORM"
    for arm in "abl_gain $ABL_GAIN" "abl_far $ABL_FAR" "abl_near $ABL_NEAR" "abl_cap $ABL_CAP" "abl_uniform $ABL_UNIFORM" "abl_speed $ABL_SPEED"; do
      add "$preset" nominal "${arm%% *}" "--baseline" "${arm#* }"
      [ "$preset" = corridor ] && add "$preset" nav_x3 "${arm%% *}" "--baseline" "${arm#* }"
    done
  done
}
learned() {
  for preset in final corridor approach; do
    for c in nominal heavy thruster_out nav_x2 nav_x3; do
      add "$preset" "$c" dcg64 "--baseline" "$DCG"
      for s in 0 300 400; do add "$preset" "$c" "e2e_s$s" "--policy results/policies/end_to_end_s$s.pt"; done
      for s in 40 41 42 43; do
        add "$preset" "$c" "rp_dflt_s$s" "--policy results/policies/residual_on_default_s$s.pt"
        add "$preset" "$c" "rp_dcg_s$s" "--policy results/policies/residual_on_dcg_s$s.pt"
      done
    done
  done
}
nocap() {
  for preset in final corridor approach; do add "$preset" nominal abl_nocap "--baseline" "$ABL_NOCAP"; done
}
"$ONLY"
run_one() {
  preset=$1; arg=$2; n=$3; rest=$4
  cfg=${rest%|*}; f=${rest##*|}
  # shellcheck disable=SC2086
  ./intouch.sh eval --preset "$preset" $arg --episodes "$n" --seeds 101 102 103 --config "$cfg" --out "$f" > "${f%.json}.log" 2>&1
  echo "$(date '+%m-%d %H:%M') $(basename "$f") rc=$?" >> runs/eval_progress.txt
}
export -f run_one
xargs -0 -n 4 -P "$P" bash -c 'run_one "$@"' _ < "$jobs_file"
touch "runs/eval_done_$ONLY"
