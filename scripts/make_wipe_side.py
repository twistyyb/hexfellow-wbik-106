"""Build the one-side wipe with an approach drive from configs/trajectories/robot_wipe_side.yaml."""
import argparse
import math
from pathlib import Path

import yaml

TEMPLATE = Path(__file__).resolve().parents[1] / 'configs/trajectories/robot_wipe_side.yaml'
APPROACH_SPEED_M_S = .05
SETTLE_S = 6.   # longer than half the 10 s base-reference window
STROKE_M, CREEP_PER_STROKE_M, STROKE_S = .2, .03, 2.5


def build(forward_m, right_m):
    if not 0 <= forward_m <= 1.5:
        raise ValueError('--forward must be within [0, 1.5] m')
    if not .06 <= abs(right_m) <= 1.5:
        raise ValueError('--right must be 0.06 to 1.5 m either way')
    document = yaml.safe_load(TEMPLATE.read_text())
    segments = document['hands']['right']
    first = next(i for i, s in enumerate(segments) if s.get('by') == [0.1, 0.0, 0.0])
    approach = [{'type': 'hold', 'duration': 1.0}]
    if forward_m > 0:
        approach.append({'type': 'line', 'by': [forward_m, 0.0, 0.0],
                         'duration': round(max(4.0, forward_m / APPROACH_SPEED_M_S), 1)})
    held_from = sum(s['duration'] for s in approach)
    approach.append({'type': 'hold', 'duration': SETTLE_S})
    count = 2 * max(1, math.ceil(abs(right_m) / (2 * CREEP_PER_STROKE_M) - 1e-9))
    step = -right_m / count
    strokes = [{'type': 'line', 'by': [STROKE_M / 2, 0.0, 0.0], 'duration': STROKE_S / 2}]
    strokes += [{'type': 'line', 'by': [STROKE_M * (-1) ** (i + 1), round(step, 5), 0.0], 'duration': STROKE_S}
                for i in range(count)]
    strokes += [{'type': 'line', 'by': [-STROKE_M / 2, 0.0, 0.0], 'duration': STROKE_S / 2},
                {'type': 'hold', 'duration': 2.0}]
    document['hands']['right'] = approach + segments[:first] + strokes
    document['name'] = f'wipe_side_fwd{forward_m:.2f}_right{right_m:+.2f}'
    document['options']['base_reference_sideways_from_s'] = held_from
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward', type=float, required=True)
    parser.add_argument('--right', type=float, default=.36)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    document = build(args.forward, args.right)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    print(f'wipe: drive {args.forward:.2f} m forward, then wipe {abs(args.right):.2f} m '
          f'{"right" if args.right > 0 else "left"}')


if __name__ == '__main__':
    main()
