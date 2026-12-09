#!/usr/bin/env bash
# Follow a line drawn on the sheet with small strokes (V, circle or plain line), then measure how much was cleaned.
#
#   scripts/trace_line.sh sim|robot [--shape circle|v|line] [--standoff 0.38] [--no-close]
#       circle (default): --radius 0.064 --advance 0.03 --circle-time 4.5   (circles whose centre follows the line)
#       v: --amplitude 0.025 --period 0.02 --accel 0.4                       (zigzag across the line)
#       [--press 0.005] [--lift 0.38] [--squiggle-file points.json] [--leg-right 0.86] [--value-drop 30]
#
# Draw one squiggle with a dark or coloured marker on the sheet (inside the solid area shown on the monitor; marks in the
# hatched part are left alone). The run lifts, looks at the sheet, plans from the mark, asks GO, scrubs, then looks again and
# prints the cleared percentage (runs/<run>/verification.json and .png). The monitor shows the photo the plan was made
# from with the planned line in red (orange: the hand's path, white: everything detected).
#
# One command, two GOs. GO 1: the robot drives up to --standoff m from the table edge (arms up). It then looks at the sheet
# again from there and plans the scrub, with the photo and the red line on the monitor. GO 2: it scrubs the line, then
# returns to the very position it started from, arms down, and ends the run. --no-close skips the approach (plan from
# where it stands). In simulation there is no camera: give --squiggle-file (JSON [[u, v], ...] metres on the sheet).
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; shift
lift= plan=() close=1 standoff=0.33 hover= liftoff=0.03 retract=0.15
while [ $# -gt 0 ]; do
  case $1 in
    --no-close) close=; shift; continue ;;
    --close) shift; continue ;;
    --lift) lift=$2 ;;
    --standoff) standoff=$2 ;;
    --height-from) export HEIGHT_FROM=$2 ;;
    --sense-height) export SENSE_HEIGHT=1; shift; continue ;;
    --scene) case $2 in */*|*.yaml) export TABLE_SCENE=$2 ;; *) export TABLE_SCENE=configs/scenes/$2.yaml ;; esac ;;       # sdh_table (default), mat_demo, whiteboard
    --hover) hover=${2:-120} ;;
    --liftoff) liftoff=$2 ;;
    --retract) retract=$2 ;;
    --shape|--amplitude|--period|--speed|--accel|--radius|--advance|--circle-time|--squiggle-file|--leg-right|--area-right|--press|--height-offset|--max-under|--max-sideways|--pick-fraction|--pick-height|--pitch|--value-drop|--saturation|--yaw-correct|--gap) plan+=("$1" "$2") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift 2
done
[ -z "$hover" ] || plan+=(--shape hover --hover-hold "$hover" --liftoff "$liftoff")
shape_given=; for a in ${plan[@]+"${plan[@]}"}; do [ "$a" = --shape ] && shape_given=1; done
[ -n "$shape_given" ] || plan+=(--shape circle)
[ -n "$lift" ] || lift=$(.venv/bin/python scripts/make_wipe_side.py --lift-for-table 0.739)   # a starting posture; the hand's drop follows the sensed height
export PLAN_SCRIPT=scripts/make_trace_plan.py
[ -z "$close" ] || export CLOSE_STANDOFF=$standoff RETRACT=$retract
# TRACK_TABLE=1 (default here): Eva's table-tracking slip correction during the scrub; run with TRACK_TABLE= to turn it off
export VERIFY=1 TRACK_TABLE=${TRACK_TABLE-1}
PLAN_ARGS="${plan[*]-}" exec scripts/robot_run.sh "$mode" sense --lift "$lift"
