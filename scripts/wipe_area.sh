#!/usr/bin/env bash
# Wipe a rectangle on the table in three rows of circles: far (chassis under the top), middle, near.
#
#   scripts/wipe_area.sh sim|robot [--table-height 0.739 | --lift 0.365] [--press 0] [options]
#
# Place the robot square to the table, front --gap back from the edge (default 0.30, the minimum), with its
# centre line on the whiteboard's close-left corner (or --corner-right m left of it).
# Options (scripts/make_wipe_area.py): --width 0.7 --depth 0.5 --gap 0.30 --corner-right 0 --leg-right <m>
#   --radius 0.08 --creep 0.03 --circle-time 4.5 --max-under 0.11 --pitch 51
#   --out-lift 0.002 --far-lift 0.001: hand raised by +/- this on the outsweep/return and far/near side
#
# Table from the head camera instead of placing by hand (no table height is typed in: the hand comes down to the
# sensed height + wipe.height_offset_m - --press, values in configs/wiping/eraser.yaml):
#   --area-right 0.06 (default): the area's left edge sits this far right of the film's close-left corner
#   --yaw-correct -5 turns a sensed table 5 deg clockwise (seen from above) about the area corner
#   scripts/wipe_area.sh robot --sense [--lift 0.38] [--leg-right 0.86] [--press 0.005]
# Day-of hover test (pad 3 cm above touch, no wiping; then scripts/hover_calibrate.py):
#   scripts/wipe_area.sh robot --sense --liftoff 0.03 --hover-hold 120
# The run moves the lift (first GO), senses the table at the measured height, plans, and asks a second GO
# before the arms and base move. --table-file <yaml> plans from an existing description.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= table= press=0 plan=() sense= file_table=
while [ $# -gt 0 ]; do
  case $1 in
    --sense) sense=1; shift; continue ;;
    --table-file) file_table=$2 ;;
    --lift) lift=$2 ;; --table-height) table=$2 ;; --press) press=$2; plan+=(--press "$2") ;;
    --width|--depth|--gap|--corner-right|--leg-right|--radius|--creep|--circle-time|--max-under|--yaw|--yaw-correct|--area-right|--pitch|--out-lift|--far-lift|--height-offset|--liftoff|--hover-hold) plan+=("$1" "$2") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
if [ -n "$sense" ]; then
  # The run moves the lift, then senses the table at the measured height and plans from it.
  if [ -z "$lift" ]; then
    lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table "${table:-0.739}")   # a starting posture; the hand's drop follows the sensed height
  fi
  PLAN_ARGS="${plan[*]-}" exec scripts/robot_run.sh "$mode" sense --lift "$lift"
fi
if [ -n "$file_table" ]; then
  plan+=(--table-file "$file_table")
  [ -n "$lift" ] || [ -n "$table" ] || lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-sensed "$file_table")
fi
if [ -z "$lift" ]; then
  lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table "${table:-0.739}")
fi
plan+=(--lift "$lift")
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t area).yaml
.venv/bin/python scripts/make_wipe_area.py ${plan[@]+"${plan[@]}"} --output "$file"
exec scripts/robot_run.sh "$mode" "$file" --lift "$lift"
