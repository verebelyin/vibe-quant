#!/usr/bin/env bash
# clmmc.10 binding runner (PRE-REGISTRATION 2026-11-29 in docs/discovery-journal.md).
# 3 arms x 3 cohorts x 4 windows = 36 evaluates at fill_granularity=1h, from the main checkout.
# Usage: scripts/research/trend_top20/run.sh [WORKERS]   (results: data/research/trend-top20/, gitignored)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
HERE=scripts/research/trend_top20
OUT=data/research/trend-top20
WORKERS=${1:-8}
git check-ignore -q "$OUT/x" || { echo "refusing: $OUT is not gitignored" >&2; exit 2; }
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/HEAD"
jobs=()
for arm in long_flat long_short long_flat_btc; do
  for cohort in top20 pre2021 legacy8; do
    for win in full h1 h2 y2026; do jobs+=("$arm $cohort $win"); done
  done
done
one() {
  set -euo pipefail
  arm=$1 cohort=$2 win=$3
  case $arm in
    long_flat) a=(--direction long_flat) ;;
    long_short) a=(--direction long_short) ;;
    long_flat_btc) a=(--direction long_flat --trend-filter BTCUSDT) ;;
  esac
  case $cohort in
    top20) u=vibe_quant/data/universe_top20.txt ;;
    *) u=$HERE/$cohort.txt ;;
  esac
  case $win in
    full) w=(--start 2020-01-01 --end 2026-11-23 --criteria $HERE/criteria_full.json) ;;
    h1) w=(--start 2020-01-01 --end 2022-06-01 --criteria $HERE/criteria_half.json) ;;
    h2) w=(--start 2022-06-01 --end 2026-11-23 --criteria $HERE/criteria_half.json) ;;
    y2026) w=(--start 2026-01-01 --end 2026-11-23) ;;
  esac
  d=$OUT/$arm-$cohort-$win
  mkdir -p "$d"
  start=$(date +%s)
  set +e
  .venv/bin/python -m vibe_quant.portfolio evaluate --signal trend --weighting time_series "${a[@]}" \
    --vol-target 0.40 --vol-lookback-days 30 --gross 1.0 --band 0.10 --spread 0.0001 \
    --fill-granularity 1h --universe "$u" "${w[@]}" --initial-balance 100000 \
    --family $HERE/family.json --draws 200 --seed 0 \
    --trials "$d/trials.jsonl" --out "$d" > "$d/stdout.log" 2> "$d/stderr.log"
  rc=$?
  set -e
  echo "$arm $cohort $win exit=$rc wall_s=$(( $(date +%s) - start ))" | tee -a "$OUT/exits.txt"
}
export -f one
export HERE OUT
printf '%s\n' "${jobs[@]}" | xargs -P "$WORKERS" -L 1 bash -c 'one $0 $1 $2'
