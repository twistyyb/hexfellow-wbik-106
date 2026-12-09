#!/usr/bin/env bash
# Run a trajectory through the whole-body runtime, in simulation or on the robot.
#
#   scripts/robot_run.sh sim   configs/trajectories/robot_base_step.yaml
#   scripts/robot_run.sh robot configs/trajectories/robot_base_step.yaml
#   scripts/robot_run.sh robot configs/trajectories/robot_wipe_still.yaml --lift 0.30
#
# --lift <m> lowers the lift (0.025 m/s, arms hanging and held) to that height before the carry startup,
# then brakes it there for the whole run. Without it the lift stays braked where it is (0.422 m at power-on).
#
# Refuses if another run is active, signs the current code (configs/local/base_<time>, from
# configs/hardware/wbik_robot), runs the robot preflight, then the run. Logs: runs/<name>/ (control.jsonl,
# finals, native_transport.json) and runs/<name>.log (everything printed). Stop with Ctrl-C; E-stop always.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; trajectory=${2:?trajectory YAML}
lift=()
if [ $# -gt 2 ]; then
  [ $# -eq 4 ] && [ "$3" = --lift ] || { echo "usage: $0 sim|robot <trajectory.yaml> [--lift <m>]" >&2; exit 2; }
  lift=(--startup-lift-m "$4")
fi
[ "$mode" = sim ] || [ "$mode" = robot ] || { echo "mode must be sim or robot" >&2; exit 2; }
sense=; [ "$trajectory" = sense ] && sense=1      # plan from the camera during the run; PLAN_ARGS for the planner
[ -n "$sense" ] || [ -f "$trajectory" ] || { echo "no trajectory $trajectory" >&2; exit 2; }
if ps -eo comm=,args= | awk '$1 ~ /^python/ && /hexfellow_deploy.cli/' | grep -q .; then
  echo "Another hexfellow run is active; close it first (Q or Ctrl-C)." >&2; exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}
export HEXFELLOW_NET_INTERFACE=${HEXFELLOW_NET_INTERFACE:-enp2s0}
stamp=$(date +%Y%m%d_%H%M%S)
binding=base_$stamp
.venv/bin/python scripts/rebind_research.py "$binding" --source configs/hardware/wbik_robot \
  --reason "$mode run of $(basename "$trajectory") at $(git rev-parse --short HEAD)" | head -n 1
deployment=configs/local/$binding/desktop.yaml
duration=900
[ -z "${CLOSE_STANDOFF:-}" ] || duration=2400     # two plans and two GOs
[ -n "$sense" ] || duration=$(.venv/bin/python - "$trajectory" <<'EOF'
import sys, yaml
document = yaml.safe_load(open(sys.argv[1]))
hands = document.get('hands', {})
lengths = [sum(s['duration'] for s in v) for v in hands.values() if isinstance(v, list)]
print(int(max(lengths) + (45 if document.get('park') else 25)) if lengths else 600)   # carry (and park) startup
EOF
)
name=${mode}_$(basename "$trajectory" .yaml)_$stamp
if [ -z "$sense" ] && grep -q '^no_carry: true' "$trajectory"; then name=${mode}_park_$stamp; carry=(--no-carry); else carry=(); fi
mkdir -p runs
wait=()
if [ -n "$sense" ]; then
  name=${mode}_sensed_area_$stamp; trajectory=runs/$name/plan.yaml; wait=(--await-trajectory)
  rm -f runs/preview.json
else
  cp "$trajectory" "runs/$name.yaml"; trajectory=runs/$name.yaml
# The 2D panel (planned trajectory, then progress): start it if needed, show the plan, open it on the monitor.
  printf '{"trajectory": "%s", "lift": %s, "mode": "%s"}\n' "$PWD/$trajectory" "${lift[1]:-null}" "$mode" > runs/preview.json
fi
# Use this checkout's panel: other checkouts on this computer run their own on other ports.
port=
for candidate in 8080 8081 8082 8083 8084; do
  if [ "$(curl -s -m 2 localhost:$candidate/runs)" = "$(cd runs && pwd -P)" ]; then
    # A panel started before the code last changed cannot read newer plans (it showed nothing): restart it.
    started=$(curl -s -m 2 localhost:$candidate/started || echo 0)
    case $started in ''|*[!0-9.]*) started=0 ;; esac      # a panel too old to answer /started (it sends a page) is stale too
    if [ -n "$(find scripts/run_panel.py src/hexfellow_deploy -name '*.py' -newermt "@${started:-0}" 2>/dev/null | head -n 1)" ]; then
      echo "Panel on $candidate predates the current code: restarting it"
      pkill -f "run_panel.py --runs runs --port $candidate" || true
      sleep 1
    else
      port=$candidate; break
    fi
  fi
  if ! curl -s -m 2 -o /dev/null localhost:$candidate/; then
    pin=(); command -v taskset >/dev/null && pin=(taskset -c 12-15)
    nohup nice -n 15 ${pin[@]+"${pin[@]}"} .venv/bin/python scripts/run_panel.py --runs runs --port $candidate ${PANEL_ARGS:---no-cameras} > runs/panel.log 2>&1 < /dev/null &
    sleep 3; port=$candidate; break
  fi
done
url=http://localhost:${port:-8080}
export PANEL_URL=$url
echo "Trajectory view: $url"
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && [ "$(curl -s -m 2 $url/watched)" != yes ]; then
  (xdg-open $url >/dev/null 2>&1 &)
fi
common=(--no-camera --trajectory "$trajectory" --duration-s "$duration" ${lift[@]+"${lift[@]}"} ${wait[@]+"${wait[@]}"}
        ${carry[@]+"${carry[@]}"} --set deployment_config="$deployment" --set timing.control_period_s=0.01)
if [ "$mode" = robot ]; then
  .venv/bin/python -m hexfellow_deploy.cli --no-camera --preflight --set deployment_config="$deployment" \
    --set timing.control_period_s=0.01 --output "runs/preflight_$stamp" | tee "runs/preflight_$stamp.log"
  echo "Robot run: $trajectory for up to $duration s on $HEXFELLOW_NET_INTERFACE. E-stop person ready, area clear."
  busy=$(ps -eo pcpu=,user=,args= --sort=-pcpu | awk '$1 > 30 && !/awk|ps -eo|run_panel/' | head -n 5 | cut -c1-110)
  [ -z "$busy" ] || printf 'WARNING: other programs are using the CPU; late commands can fault the robot. Stop them first:\n%s\n' "$busy"
  [ ${#lift[@]} -eq 0 ] || echo "The lift first moves to ${lift[1]} m with the arms hanging: keep the hands clear of the table."
  [ -z "$sense" ] || echo "This GO connects and moves only the lift. The table is then sensed, and a second GO moves arms and base."
  read -r -p "Type GO to start: " answer
  [ "$answer" = GO ] || { echo "Not started."; exit 1; }
  common+=(--execute --confirm-onsite-ready)
fi
echo "Run folder: runs/$name   log: runs/$name.log"
if [ "$mode" = robot ]; then
  # Head camera video into runs/$name/head.mp4: starts once the camera is free, at low priority, stops with the run.
  # TRACK_TABLE=1: track the table for the slip correction instead (also records head.mp4); sensed runs only.
  camera_script=record_head.py; [ -z "${TRACK_TABLE:-}" ] || camera_script=track_table.py
  .venv/bin/python scripts/$camera_script > "runs/record_$stamp.log" 2>&1 < /dev/null &
  recorder=$!
fi
if [ -n "$sense" ]; then
  # The helper reads the terminal; the run stays in the foreground so Ctrl-C reaches it.
  .venv/bin/python scripts/sense_and_plan.py "runs/$name" "$mode" ${CAMERA_LIFT:+--camera-lift $CAMERA_LIFT} ${TRACK_TABLE:+--track-table} ${CLOSE_STANDOFF:+--close $CLOSE_STANDOFF} ${HEIGHT_FROM:+--height-from $HEIGHT_FROM} ${SENSE_HEIGHT:+--sense-height} ${TABLE_SCENE:+--table $TABLE_SCENE} ${RETRACT:+--retract $RETRACT} -- ${PLAN_ARGS:-} &
  helper=$!
  .venv/bin/python -m hexfellow_deploy.cli "${common[@]}" --output "runs/$name" > "runs/$name.log" 2>&1 || true
  kill "$helper" 2>/dev/null || true
  grep -E '"fault"|"status"' "runs/$name.log" | tail -n 1 | cut -c1-300
else
  .venv/bin/python -m hexfellow_deploy.cli "${common[@]}" --output "runs/$name" 2>&1 | tee "runs/$name.log"
fi
if [ -n "${recorder:-}" ]; then
  sleep 2; kill "$recorder" 2>/dev/null || true; wait "$recorder" 2>/dev/null || true
  tail -n 1 "runs/record_$stamp.log"
fi
.venv/bin/python scripts/summarize_run.py "runs/$name" | tee -a "runs/$name.log"
# How much of the marks were cleaned: a second look at the sheet after the run (VERIFY=1; scripts/trace_line.sh sets it).
if [ -n "${VERIFY:-}" ] && [ "$mode" = robot ] && [ -n "$sense" ]; then
  .venv/bin/python scripts/verify_clean.py "runs/$name" 2>&1 | tee -a "runs/$name.log" || true
fi
# Figures data (CSV, plots) for the run, niced and in the background so the next run isn't held up.
if [ -f "runs/$name/control.jsonl" ]; then
  nohup nice -n 15 .venv/bin/python scripts/export_run.py "runs/$name" > "runs/$name.export.log" 2>&1 < /dev/null &
fi
