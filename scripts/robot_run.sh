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
[ -f "$trajectory" ] || { echo "no trajectory $trajectory" >&2; exit 2; }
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
duration=$(.venv/bin/python - "$trajectory" <<'EOF'
import sys, yaml
document = yaml.safe_load(open(sys.argv[1]))
hands = document.get('hands', {})
lengths = [sum(s['duration'] for s in v) for v in hands.values() if isinstance(v, list)]
print(int(max(lengths) + 25) if lengths else 600)   # 25 s covers the carry startup
EOF
)
name=${mode}_$(basename "$trajectory" .yaml)_$stamp
common=(--no-camera --trajectory "$trajectory" --duration-s "$duration" ${lift[@]+"${lift[@]}"}
        --set deployment_config="$deployment" --set timing.control_period_s=0.01)
if [ "$mode" = robot ]; then
  .venv/bin/python -m hexfellow_deploy.cli --no-camera --preflight --set deployment_config="$deployment" \
    --set timing.control_period_s=0.01 --output "runs/preflight_$stamp" | tee "runs/preflight_$stamp.log"
  echo "Robot run: $trajectory for up to $duration s on $HEXFELLOW_NET_INTERFACE. E-stop person ready, area clear."
  [ ${#lift[@]} -eq 0 ] || echo "The lift first moves to ${lift[1]} m with the arms hanging: keep the hands clear of the table."
  read -r -p "Type GO to start: " answer
  [ "$answer" = GO ] || { echo "Not started."; exit 1; }
  common+=(--execute --confirm-onsite-ready)
fi
echo "Run folder: runs/$name   log: runs/$name.log"
.venv/bin/python -m hexfellow_deploy.cli "${common[@]}" --output "runs/$name" 2>&1 | tee "runs/$name.log"
.venv/bin/python scripts/summarize_run.py "runs/$name" | tee -a "runs/$name.log"
