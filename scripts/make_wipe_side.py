"""Build the one-side wipe with an approach drive from configs/trajectories/robot_wipe_side.yaml."""
import argparse
import math
from pathlib import Path

import yaml

TEMPLATE = Path(__file__).resolve().parents[1] / 'configs/trajectories/robot_wipe_side.yaml'
APPROACH_SPEED_M_S = .05
TURN_S, REACH_S = 8., 2.   # shortest wrist turn while approaching; final forward reach
SETTLE_S = 6.   # longer than half the 10 s base-reference window
STROKE_M, STROKE_S = .2, 2.5
PITCH_DOWN_DEG = 49.   # gripper axis below horizontal, toward the far edge
CREEP_PER_STROKE_M = .012   # 2.5x the passes of the original 3 cm; smaller scrubs each spot more times


def build(forward_m, right_m, creep_m=CREEP_PER_STROKE_M, pitch_deg=PITCH_DOWN_DEG):
    if not 0 <= forward_m <= 1.5:
        raise ValueError('--forward must be within [0, 1.5] m')
    if not .06 <= abs(right_m) <= 1.5:
        raise ValueError('--right must be 0.06 to 1.5 m either way')
    if not .005 <= creep_m <= .05:
        raise ValueError('--creep must be within [0.005, 0.05] m per stroke')
    document = yaml.safe_load(TEMPLATE.read_text())
    segments = document['hands']['right']
    if not 40 <= pitch_deg <= 52:
        raise ValueError('--pitch must be 40 to 52 deg below horizontal (the wrist limits elsewhere)')
    next(s for s in segments if 'rotate' in s)['rotate']['angle_deg'] = float(pitch_deg)
    tilt = next(s for s in segments if 'rotate' in s)
    # One motion with every joint at once: drive to the table while the wrist turns and the arm lowers.
    approach = [{'type': 'hold', 'duration': 1.0},
                {'type': 'line', 'by': [forward_m, 0.0, tilt['by'][2]], 'rotate': tilt['rotate'],
                 'duration': round(max(TURN_S, forward_m / APPROACH_SPEED_M_S), 1)}]
    held_from = sum(s['duration'] for s in approach)
    approach += [{'type': 'hold', 'duration': SETTLE_S},
                 {'type': 'line', 'by': [tilt['by'][0], 0.0, 0.0], 'duration': REACH_S},
                 {'type': 'hold', 'duration': .5}]
    count = 2 * max(1, math.ceil(abs(right_m) / (2 * creep_m) - 1e-9))
    step = -right_m / count
    strokes = [{'type': 'line', 'by': [STROKE_M / 2, 0.0, 0.0], 'duration': STROKE_S / 2}]
    strokes += [{'type': 'line', 'by': [STROKE_M * (-1) ** (i + 1), round(step, 5), 0.0], 'duration': STROKE_S}
                for i in range(count)]
    strokes += [{'type': 'line', 'by': [-STROKE_M / 2, 0.0, 0.0], 'duration': STROKE_S / 2},
                {'type': 'hold', 'duration': 2.0}]
    document['hands']['right'] = approach + strokes
    reach_from, wipe_from = held_from + SETTLE_S, held_from + SETTLE_S + REACH_S + .5
    end = sum(s['duration'] for s in approach + strokes)
    document['stages'] = [['Approach table: drive forward, turn wrist, lower', 0.0, held_from],
                          ['Settle at the table', held_from, reach_from],
                          ['Reach to the start position', reach_from, wipe_from],
                          ['Wipe: strokes while sliding sideways', wipe_from, end]]
    document['name'] = f'wipe_side_fwd{forward_m:.2f}_right{right_m:+.2f}'
    document['options']['base_reference_sideways_from_s'] = held_from
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward', type=float, required=True)
    parser.add_argument('--right', type=float, default=.36)
    parser.add_argument('--creep', type=float, default=CREEP_PER_STROKE_M)
    parser.add_argument('--pitch', type=float, default=PITCH_DOWN_DEG)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    document = build(args.forward, args.right, args.creep, args.pitch)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    print(f'wipe: drive {args.forward:.2f} m forward, then wipe {abs(args.right):.2f} m '
          f'{"right" if args.right > 0 else "left"}, {args.creep * 100:.1f} cm sideways per stroke')


if __name__ == '__main__':
    main()
