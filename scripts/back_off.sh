#!/usr/bin/env bash
# Lift the right hand 8 cm and back the base straight off, from wherever the robot stands now. Needs no earlier
# run (unlike park.sh), and leaves the arms as they are.
#
#   scripts/back_off.sh sim|robot [metres, default 0.4]
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; back=${2:-0.4}
seconds=$(.venv/bin/python -c "print(round(max(4., $back / .06), 2))")
mkdir -p runs
cat > runs/back_off.yaml <<YAML
name: back_off
frame: start
no_carry: true
hands:
  right:
  - {type: hold, duration: 1.0}
  - {type: line, duration: 3.0, by: [0, 0, 0.08]}
  - {type: line, duration: $seconds, by: [-$back, 0, 0]}
  - {type: hold, duration: 1.0}
  left: hold
base:
- {type: hold, duration: 1.0}
- {type: hold, duration: 3.0}
- {type: line, duration: $seconds, by: [-$back, 0, 0]}
- {type: hold, duration: 1.0}
options: {idle_arm: hold_in_base, base_reference_cost: 1000, base_reference_yaw_cost: 500, base_damping_linear: 1000, base_damping_yaw: 500}
YAML
echo "Backing $back m straight: check that the way behind the robot is clear."
exec scripts/robot_run.sh "$mode" runs/back_off.yaml
