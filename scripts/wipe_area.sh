#!/usr/bin/env bash
# Wipe a rectangle on the table in three rows of circles: far (chassis under the top), middle, near.
#
#   scripts/wipe_area.sh sim|robot [--table-height 0.75 | --lift 0.365] [--press 0] [options]
#
# Place the robot square to the table, front --gap back from the edge (default 0.30, the minimum), with its
# centre line on the whiteboard's close-left corner (or --corner-right m left of it).
# Options (scripts/make_wipe_area.py): --width 0.5 --depth 0.5 --gap 0.30 --corner-right 0 --leg-right <m>
#   --radius 0.08 --creep 0.012 --circle-time 3 --max-under 0.11
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= table= press=0 plan=()
while [ $# -gt 0 ]; do
  case $1 in
    --lift) lift=$2 ;; --table-height) table=$2 ;; --press) press=$2 ;;
    --width|--depth|--gap|--corner-right|--leg-right|--radius|--creep|--circle-time|--max-under) plan+=("$1" "$2") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
if [ -z "$lift" ]; then
  lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table "${table:-0.75}" --press "$press")
fi
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t area).yaml
.venv/bin/python scripts/make_wipe_area.py ${plan[@]+"${plan[@]}"} --output "$file"
exec scripts/robot_run.sh "$mode" "$file" --lift "$lift"
