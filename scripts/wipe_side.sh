#!/usr/bin/env bash
# Wipe one table side: lift to height, arms to the carry pose, drive forward toward the table, then wipe
# while the base slides sideways. The robot has no table keep-out here: you choose a safe --forward.
#
#   scripts/wipe_side.sh sim|robot --lift 0.31 --forward 0.30 [--right 0.36] [--creep 0.012]
#
#   --lift     lift height in m (for a table of height H and 3 cm hover: H + 0.03 - 0.474)
#   --forward  how far the base drives toward the table after the carry, m. Start gap (base front to
#              table edge) minus the gap you want to keep (about 0.03).
#   --right    sideways wipe length, m (default 0.36; negative wipes to the left)
#   --pitch    gripper angle below horizontal, deg (default 49; 40 to 52)
#   --creep    sideways advance per stroke, m (default 0.012; smaller scrubs more, takes longer)
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= forward= right=0.36 creep=0.012 pitch=49
while [ $# -gt 0 ]; do
  case $1 in
    --lift) lift=$2 ;; --forward) forward=$2 ;; --right) right=$2 ;; --creep) creep=$2 ;; --pitch) pitch=$2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
[ -n "$lift" ] && [ -n "$forward" ] || { echo "usage: $0 sim|robot --lift <m> --forward <m> [--right <m>] [--creep <m>]" >&2; exit 2; }
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t wipe).yaml
.venv/bin/python scripts/make_wipe_side.py --forward "$forward" --right "$right" --creep "$creep" --pitch "$pitch" --output "$file"
exec scripts/robot_run.sh "$mode" "$file" --lift "$lift"
