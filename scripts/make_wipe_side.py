"""Build the one-side wipe with an approach drive from configs/trajectories/robot_wipe_side.yaml."""
import argparse
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'configs/trajectories/robot_wipe_side.yaml'
ERASER = ROOT / 'configs/wiping/eraser.yaml'
GRASP_Z_AT_LIFT_0_M = .474             # grasp-point height of the wiping posture with the lift at 0
CIRCLE_RADIUS_M, CIRCLE_S = .06, 4.5    # radius and time per circle
APPROACH_SPEED_M_S = .05
TURN_S, REACH_S = 8., 2.   # shortest wrist turn while approaching; final forward reach
SETTLE_S = 6.   # longer than half the 10 s base-reference window
STROKE_M, STROKE_S = .2, 2.5
PITCH_DOWN_DEG = yaml.safe_load(ERASER.read_text()).get('wipe', {}).get('pitch_deg', 51.)   # gripper axis below horizontal, toward the far edge: the hover-test value
CREEP_PER_STROKE_M = .012   # 2.5x the passes of the original 3 cm; smaller scrubs each spot more times


def lift_for_table(table_height_m, press_m=0.):
    """(lift, grasp height above the table) matching the calibrated contact; press_m lowers the hand more."""
    contact = yaml.safe_load(ERASER.read_text())['contact']
    lift = contact['lift_m'] + table_height_m - contact['table_height_m'] - press_m
    if not .002 <= lift <= .42:
        raise ValueError(f'table height {table_height_m} m needs lift {lift:.3f} m, outside 0.002-0.420')
    return round(lift, 4), round(lift + GRASP_Z_AT_LIFT_0_M - table_height_m, 4)


def lift_for_sensed(height_m):
    """Lift for a camera-sensed height: relative to the camera's own reading of the calibration table, once
    recorded (contact.sensed_table_height_m); until then the calibrated lift, since it is the same table."""
    contact = yaml.safe_load(ERASER.read_text())['contact']
    reference = contact.get('sensed_table_height_m')
    if reference is None:
        return contact['lift_m'], f'no camera reference recorded yet: keeping the calibrated lift {contact["lift_m"]} m'
    lift = contact['lift_m'] + height_m - reference
    if not .002 <= lift <= .42 or abs(height_m - reference) > .03:
        raise ValueError(f'sensed height {height_m:.3f} m differs from the reference {reference:.3f} m by too much')
    return round(lift, 4), f'camera reads {1000 * (height_m - reference):+.0f} mm from the reference: lift {lift:.3f} m'


def build(forward_m, right_m, creep_m=CREEP_PER_STROKE_M, pitch_deg=PITCH_DOWN_DEG, pattern='zigzag',
          radius_m=CIRCLE_RADIUS_M, circle_s=CIRCLE_S):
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
    if pattern == 'circles':
        if not .02 <= radius_m <= .10:
            raise ValueError('--radius must be 0.02 to 0.10 m')
        if not 1.5 <= circle_s <= 10:
            raise ValueError('--circle-time must be 1.5 to 10 s per circle')
        turns = max(1, math.ceil(abs(right_m) / creep_m - 1e-9))   # creep_m: sideways advance per circle
        strokes = [{'type': 'line', 'by': [-radius_m, 0.0, 0.0], 'duration': 2.0},
                   {'type': 'circle', 'radius': radius_m, 'normal': [0, 0, 1], 'toward': [1, 0, 0], 'turns': turns,
                    'duration': turns * circle_s, 'ramp': 1.5, 'drift': [0.0, -right_m, 0.0]},
                   {'type': 'hold', 'duration': 2.0}]
    elif pattern != 'zigzag':
        raise ValueError('--pattern must be zigzag or circles')
    document['hands']['right'] = approach + strokes
    reach_from, wipe_from = held_from + SETTLE_S, held_from + SETTLE_S + REACH_S + .5
    end = sum(s['duration'] for s in approach + strokes)
    document['stages'] = [['Approach table: drive forward, turn wrist, lower', 0.0, held_from],
                          ['Settle at the table', held_from, reach_from],
                          ['Reach to the start position', reach_from, wipe_from],
                          [f'Wipe: {pattern} while sliding sideways', wipe_from, end]]
    document['name'] = f'wipe_{pattern}_fwd{forward_m:.2f}_right{right_m:+.2f}'
    document['options']['base_reference_sideways_from_s'] = held_from
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward', type=float)
    parser.add_argument('--pattern', default='zigzag', choices=['zigzag', 'circles'])
    parser.add_argument('--radius', type=float, default=CIRCLE_RADIUS_M)
    parser.add_argument('--circle-time', type=float, default=CIRCLE_S)
    parser.add_argument('--lift-for-table', type=float, metavar='HEIGHT', help='print the lift for this table height')
    parser.add_argument('--lift-for-sensed', metavar='TABLE_YAML', help='print the lift for a sensed table description')
    parser.add_argument('--press', type=float, default=0., help='with --lift-for-table, lower the hand this much more')
    parser.add_argument('--right', type=float, default=.36)
    parser.add_argument('--creep', type=float, default=CREEP_PER_STROKE_M)
    parser.add_argument('--pitch', type=float, default=PITCH_DOWN_DEG)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.lift_for_sensed is not None:
        height = yaml.safe_load(Path(args.lift_for_sensed).read_text())['table']['surface_height_m']
        lift, note = lift_for_sensed(height)
        print(round(lift - args.press, 4))
        print(f'sensed table height {height:.3f} m; {note}', file=sys.stderr)
        return
    if args.lift_for_table is not None:
        lift, above = lift_for_table(args.lift_for_table, args.press)
        print(lift)
        print(f'table {args.lift_for_table} m: lift {lift} m, grasp point {100 * above:.1f} cm above it', file=sys.stderr)
        return
    if args.forward is None or args.output is None:
        parser.error('--forward and --output are required')
    document = build(args.forward, args.right, args.creep, args.pitch, args.pattern, args.radius, args.circle_time)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    print(f'wipe: drive {args.forward:.2f} m forward, then wipe {abs(args.right):.2f} m '
          f'{"right" if args.right > 0 else "left"} in {args.pattern}, {args.creep * 100:.1f} cm sideways per '
          f'{"circle" if args.pattern == "circles" else "stroke"}'
          + (f', {args.circle_time:g} s per circle ({200 * math.pi * args.radius / args.circle_time:.0f} cm/s)'
             if args.pattern == 'circles' else ''))


if __name__ == '__main__':
    main()
