#!/usr/bin/env bash
# Wipe a rectangle on the table in three rows of circles: far (chassis under the top), middle, near.
#
#   scripts/wipe_area.sh sim|robot [--table-height 0.75 | --lift 0.365] [--press 0] [options]
#
# Place the robot square to the table, front --gap back from the edge (default 0.30, the minimum), with its
# centre line on the whiteboard's close-left corner (or --corner-right m left of it).
# Options (scripts/make_wipe_area.py): --width 0.5 --depth 0.5 --gap 0.30 --corner-right 0 --leg-right <m>
#   --radius 0.08 --creep 0.012 --circle-time 4.5 --max-under 0.11
#
# Table from the head camera (Eva's ZED sensing) instead of placing by hand:
#   --yaw -5 for a table turned 5 deg clockwise (seen from above), when placing by hand
#   scripts/wipe_area.sh robot --sense --sense-lift <lift the robot reports now> [--leg-right m]
# senses configs/scenes/whiteboard.yaml into runs/sensed_table.yaml and plans from it; --table-file <yaml>
# plans from an existing description. The robot must not move between sensing and the run.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= table= press=0 plan=() sense= sense_lift= file_table=
while [ $# -gt 0 ]; do
  case $1 in
    --sense) sense=1; shift; continue ;;
    --sense-lift) sense_lift=$2 ;; --table-file) file_table=$2 ;;
    --lift) lift=$2 ;; --table-height) table=$2 ;; --press) press=$2 ;;
    --width|--depth|--gap|--corner-right|--leg-right|--radius|--creep|--circle-time|--max-under|--yaw) plan+=("$1" "$2") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
if [ -n "$sense" ]; then
  [ -n "$sense_lift" ] || { echo "--sense needs --sense-lift <m>, the lift height now (0.422 after power-on)" >&2; exit 2; }
  file_table=runs/sensed_table.yaml
  rm -f "$file_table"
  .venv/bin/python scripts/sense_table_zed.py --table configs/scenes/whiteboard.yaml --lift-m "$sense_lift" --out "$file_table"
fi
if [ -n "$file_table" ]; then
  plan+=(--table-file "$file_table")
  [ -n "$lift" ] || [ -n "$table" ] || lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-sensed "$file_table" --press "$press")
fi
if [ -z "$lift" ]; then
  lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table "${table:-0.75}" --press "$press")
fi
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t area).yaml
.venv/bin/python scripts/make_wipe_area.py ${plan[@]+"${plan[@]}"} --output "$file"
exec scripts/robot_run.sh "$mode" "$file" --lift "$lift"
