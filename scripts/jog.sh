#!/usr/bin/env bash
# Drive the robot to a new spot with the whole-body controller: both hands move together by (dx, dy)
# metres (x forward, y left) and turn by yaw degrees, and the base carries them. Slow: 4 cm/s, 6 deg/s.
#
#   scripts/jog.sh sim   0.5 0 0      # 50 cm forward, in simulation
#   scripts/jog.sh robot 0 -0.3 0     # 30 cm to the right, on the robot
#   scripts/jog.sh robot 0 0 45       # turn 45 deg left in place
#
# Goes through scripts/robot_run.sh (carry startup, preflight, GO prompt, logs). Odometry restarts at
# zero on every run, so each jog is relative to where the robot is.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?sim or robot}; dx=${2:?dx m}; dy=${3:?dy m}; yaw=${4:-0}
file=$(mktemp --suffix=.yaml 2>/dev/null || mktemp -t jog).yaml
.venv/bin/python - "$dx" "$dy" "$yaw" "$file" <<'EOF'
import math, sys, yaml
dx, dy, yaw, path = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
if math.hypot(dx, dy) > 2.0 or abs(yaw) > 180:
    sys.exit('jog at most 2 m and 180 deg at a time')
duration = max(4.0, math.hypot(dx, dy) / 0.04, abs(yaw) / 6.0)
# Turns go around the base centre: the right hand (carry pose, ~0.51 m ahead and 0.25 m right of the base
# centre) moves along an arc in small steps while turning, and the left hand follows it rigidly.
hand = (0.506, -0.245)
steps = max(1, int(math.ceil(abs(yaw) / 5.)))
moves = []
for k in range(1, steps + 1):
    a = math.radians(yaw) * k / steps
    turned = (math.cos(a) * hand[0] - math.sin(a) * hand[1], math.sin(a) * hand[0] + math.cos(a) * hand[1])
    f = k / steps
    move = {'type': 'line', 'to': [round(turned[0] - hand[0] + f * dx, 4), round(turned[1] - hand[1] + f * dy, 4), 0.0],
            'duration': round(duration / steps, 2)}
    if yaw:
        move['rotate'] = {'axis': [0, 0, 1], 'angle_deg': yaw / steps}
    moves.append(move)
document = {'name': f'jog_{dx:+.2f}_{dy:+.2f}_{yaw:+.0f}', 'frame': 'start',
            'hands': {'right': [{'type': 'hold', 'duration': 2.0}, *moves, {'type': 'hold', 'duration': 3.0}],
                      'left': {'follow': 'right'}},
            'options': {'base_reference_cost': 1000, 'base_reference_yaw_cost': 500}}
open(path, 'w').write(yaml.safe_dump(document, sort_keys=False))
print(f'jog {dx:+.2f} m forward, {dy:+.2f} m left, {yaw:+.0f} deg over {duration:.0f} s')
EOF
exec scripts/robot_run.sh "$mode" "$file"
