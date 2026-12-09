#!/usr/bin/env bash
# Back the base straight away from the table with the arms left as they are (no carry startup), e.g. when it was
# placed closer than 0.30 m for scripts/make_pick_place.py.
#
#   scripts/back_up.sh sim|robot [0.30]
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; back=${2:-0.30}
mkdir -p runs
.venv/bin/python - "$back" > runs/back_up.yaml <<'EOF'
import sys, yaml
back = float(sys.argv[1])
assert 0 < back <= 1, 'back up 0 to 1 m'
path = [{'type': 'hold', 'duration': 1.}, {'type': 'line', 'by': [-back, 0., 0.], 'duration': round(max(4., back / .06), 2)},
        {'type': 'hold', 'duration': 1.}]
print(yaml.safe_dump(dict(
    name='back_up', frame='start', no_carry=True, hands={'right': path, 'left': 'hold'}, base=path,
    options=dict(idle_arm='hold_in_base', base_reference_cost=1000, base_reference_yaw_cost=500,
                 base_damping_linear=1000, base_damping_yaw=500)), sort_keys=False))
EOF
echo "Back the base $back m straight back, arms as they are. Check behind the robot is clear."
exec scripts/robot_run.sh "$mode" runs/back_up.yaml
