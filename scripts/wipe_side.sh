#!/usr/bin/env bash
# Wipe one table side: lift to height, arms to the carry pose, drive forward toward the table, then wipe
# while the base slides sideways. The robot has no table keep-out here: you choose a safe --forward.
#
#   scripts/wipe_side.sh sim|robot --lift 0.31 --forward 0.30 [--right 0.36] [--creep 0.012]
#
#   --lift     lift height in m, or instead:
#   --table-height H  lift from the eraser contact calibration (configs/wiping/eraser.yaml)
#   --press    with --table-height, lower the hand this much more, m (default 0)
#   --pattern  zigzag (default) or circles; --radius circle radius, m (default 0.06). With circles, --creep
#              is the sideways advance per circle. --circle-time seconds per circle (default 4.5; 1.5 to 10).
#   --forward  how far the base drives toward the table after the carry, m. Start gap (base front to
#              table edge) minus the gap you want to keep (about 0.03).
#   --right    sideways wipe length, m (default 0.36; negative wipes to the left)
#   --pitch    gripper angle below horizontal, deg (default 49; 40 to 52)
#   --creep    sideways advance per stroke, m (default 0.012; smaller scrubs more, takes longer)
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= forward= right=0.36 creep=0.012 pitch=49 table= press=0 pattern=zigzag radius=0.06 circle_time=4.5
while [ $# -gt 0 ]; do
  case $1 in
    --lift) lift=$2 ;; --forward) forward=$2 ;; --right) right=$2 ;; --creep) creep=$2 ;; --pitch) pitch=$2 ;; --table-height) table=$2 ;; --press) press=$2 ;;
    --pattern) pattern=$2 ;; --radius) radius=$2 ;; --circle-time) circle_time=$2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
if [ -n "$table" ]; then
  [ -z "$lift" ] || { echo "give --lift or --table-height, not both" >&2; exit 2; }
  lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table "$table" --press "$press")
fi
[ -n "$lift" ] && [ -n "$forward" ] || { echo "usage: $0 sim|robot --lift <m> --forward <m> [--right <m>] [--creep <m>]" >&2; exit 2; }
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t wipe).yaml
.venv/bin/python scripts/make_wipe_side.py --forward "$forward" --right "$right" --creep "$creep" --pitch "$pitch" --pattern "$pattern" --radius "$radius" --circle-time "$circle_time" --output "$file"
exec scripts/robot_run.sh "$mode" "$file" --lift "$lift"
