#!/usr/bin/env bash
# Follow a line drawn on the sheet with small strokes (V, circle or plain line), then measure how much was cleaned.
#
#   scripts/trace_line.sh sim|robot [--shape v|circle|line] [--amplitude 0.015] [--period 0.03] [--speed 0.03]
#                         [--press 0.005] [--lift 0.38] [--squiggle-file points.json] [--leg-right 0.86]
#
# Draw one squiggle with a dark or coloured marker on the sheet (inside the solid area shown on the monitor; marks in the
# hatched part are left alone). The run lifts, looks at the sheet, plans from the mark, asks GO, wipes, then looks again and
# prints the cleared percentage (runs/<run>/verification.json and .png). In simulation there is no camera:
# give --squiggle-file (JSON [[u, v], ...] metres on the sheet), or CAMERA_LIFT=<m> to use the real camera.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= plan=()
while [ $# -gt 0 ]; do
  case $1 in
    --lift) lift=$2 ;;
    --shape|--amplitude|--period|--speed|--accel|--squiggle-file|--leg-right|--area-right|--press|--height-offset|--max-under|--max-sideways|--pitch|--value-drop|--saturation|--yaw-correct|--gap) plan+=("$1" "$2") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
[ -n "$lift" ] || lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table 0.739)   # a starting posture; the hand's drop follows the sensed height
# TRACK_TABLE=1 (default here): Eva's table-tracking slip correction; run with TRACK_TABLE= to turn it off
export PLAN_SCRIPT=scripts/make_trace_plan.py VERIFY=1 TRACK_TABLE=${TRACK_TABLE-1}
PLAN_ARGS="${plan[*]-}" exec scripts/robot_run.sh "$mode" sense --lift "$lift"
