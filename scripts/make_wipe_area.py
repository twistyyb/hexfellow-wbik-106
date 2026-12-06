"""Plan a wipe of a rectangle on the table in three rows of circles, far row first, the chassis partly under
the top for the far row.

Area coordinates: u to the right along the near table edge from the area's close-left corner (matched to the
whiteboard's), v in from the edge. The robot starts square to the edge, its front --gap back from it, and the
corner --corner-right to the right of its centre line. Geometry is the sim model's (docs/TABLE_APPROACH_PLAN.md).
No keep-out runs on the robot: the limits here are checked on the plan only.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_wipe_side import ERASER, TEMPLATE, PITCH_DOWN_DEG, lift_for_table  # noqa: E402

FRONT_M = .309                 # chassis front ahead of the base centre
GRASP_AHEAD_M = .5659          # grasp point ahead of the base centre at mid-circle (carry .5059 + .06)
HAND_RIGHT_M = .2453           # right hand to the right of the base centre
CHASSIS_HALF_WIDTH_M = .23
CARRY_POSE = np.array([.5059, -.2453])
DROP_M, HOVER_M = .104, .05    # carry to wiping height; stay this much higher until at the far row
PRE_GAP_M = .10                # slide sideways at least this far back, then go straight in
APPROACH_M_S, STEP_M_S = .05, .04
LEG_CLEARANCE_M = .05
EXIT_GAP_M = .30


def line(base, arm=(0., 0., 0.), duration=1., **extra):
    """One move: the base by (forward, left), the hand by the same plus the arm's own (x, y, z)."""
    x, y, ax, ay, az = (float(v) for v in (*base, *arm))
    duration = round(float(duration), 2)
    hand = {'type': 'line', 'by': [round(x + ax, 5), round(y + ay, 5), round(az, 5)], 'duration': duration, **extra}
    return hand, {'type': 'line', 'by': [round(x, 5), round(y, 5), 0.0], 'duration': duration}


def hold(duration):
    return {'type': 'hold', 'duration': duration}, {'type': 'hold', 'duration': duration}


def build(width_m=.5, depth_m=.5, gap_m=.30, corner_right_m=0., leg_right_m=None, radius_m=.08, creep_m=.012,
          circle_s=3., max_under_m=.11, max_sideways_m=.36, pitch_deg=PITCH_DOWN_DEG):
    eraser = yaml.safe_load(ERASER.read_text())
    pad_depth, pad_width = eraser['pad_size_m']
    if not gap_m >= .30:
        raise ValueError('--gap must be at least 0.30 m: the arms swing up from hanging during the carry')
    if not .02 <= radius_m <= .10:
        raise ValueError('--radius must be 0.02 to 0.10 m')
    reach = radius_m + pad_depth / 2
    rows_v = [depth_m - reach, depth_m / 2, reach]                         # far, middle, near circle centres
    gaps = [GRASP_AHEAD_M - FRONT_M - v for v in rows_v]
    if gaps[0] < -max_under_m - 1e-9:
        raise ValueError(f'The far row needs the chassis {-gaps[0] * 100:.1f} cm under the table, more than '
                         f'{max_under_m * 100:.0f} cm: use a smaller --depth or a bigger --radius')
    if depth_m / 3 > 2 * reach:
        raise ValueError('Three rows leave gaps at this depth and radius')
    left_u, right_u = radius_m + pad_width / 2, width_m - radius_m - pad_width / 2
    travel = right_u - left_u
    if not 0 < travel <= max_sideways_m + 1e-9:
        raise ValueError(f'Each row needs {travel * 100:.0f} cm of sideways travel; the limit is '
                         f'{max_sideways_m * 100:.0f} cm (change --width or --radius)')
    base_u = lambda hand_u: hand_u - HAND_RIGHT_M
    rightmost_chassis = base_u(right_u) + CHASSIS_HALF_WIDTH_M
    if leg_right_m is not None and rightmost_chassis > leg_right_m - LEG_CLEARANCE_M:
        raise ValueError(f'The chassis reaches {rightmost_chassis:.2f} m right of the corner; with the leg at '
                         f'{leg_right_m:.2f} m it needs to stay under {leg_right_m - LEG_CLEARANCE_M:.2f} m')
    start_u = -corner_right_m                                              # base centre at the start
    forward = lambda gap: gap_m - gap                                      # base displacement to reach that gap
    left = lambda u: -(u - start_u)

    turns = max(1, math.ceil(travel / creep_m - 1e-9))
    tilt = {'axis': [0, 1, 0], 'angle_deg': float(pitch_deg)}
    moves, stages, t = [], [], 0.

    def add(label, *new):
        nonlocal t
        length = sum(hand['duration'] for hand, _ in new)
        moves.extend(new)
        if stages and stages[-1][0] == label:
            stages[-1][2] = round(t + length, 2)
        else:
            stages.append([label, round(t, 2), round(t + length, 2)])
        t += length

    position = np.array([forward(PRE_GAP_M), left(base_u(left_u))])
    arm_x = GRASP_AHEAD_M - radius_m - CARRY_POSE[0]                      # circles start on their near side
    add('Approach: slide in line, turn wrist', hold(1.),
        line(position, (arm_x, 0., -(DROP_M - HOVER_M)), max(8., np.linalg.norm(position) / APPROACH_M_S),
             rotate=tilt))
    into = forward(gaps[0]) - position[0]
    add(f'Go straight in, {-gaps[0] * 100:.0f} cm under the edge', line((into, 0.), duration=max(3., abs(into) / APPROACH_M_S)),
        hold(2.), line((0., 0.), (0., 0., -HOVER_M), 2.5), hold(.5))
    u = left_u
    for index, (name, gap) in enumerate(zip(('far', 'middle', 'near'), gaps)):
        target = right_u if index % 2 == 0 else left_u
        drift = [0.0, round(float(-(target - u)), 5), 0.0]
        circle = dict(type='circle', normal=[0, 0, 1], toward=[1, 0, 0], turns=turns, ramp=1.5,
                      duration=round(turns * circle_s, 2), drift=drift)
        add(f'Wipe {name} row ({"rightward" if target > u else "leftward"})',
            (dict(circle, radius=radius_m), dict(circle, radius=1e-6)))
        u = target
        if index < 2:
            step = gap - gaps[index + 1]                                   # negative: backing out
            add('Step out to the next row', hold(.5), line((step, 0.), duration=max(3., abs(step) / STEP_M_S)), hold(.5))
    back = gaps[2] - EXIT_GAP_M
    add('Lift off and back away', hold(1.), line((0., 0.), (0., 0., .08), 2.),
        line((back, 0.), duration=max(4., abs(back) / APPROACH_M_S)), hold(2.))

    template = yaml.safe_load(TEMPLATE.read_text())
    options = {k: v for k, v in template['options'].items() if not k.startswith('base_reference')}
    options.update(base_reference_cost=1000, base_reference_yaw_cost=500)
    edge_x, corner_y = gap_m + FRONT_M, -corner_right_m
    return dict(name=f'wipe_area_{width_m:.2f}x{depth_m:.2f}', frame='start',
                hands={'right': [hand for hand, _ in moves], 'left': 'hold'}, base=[base for _, base in moves],
                options=options, stages=stages,
                area_view=dict(edge_x=round(edge_x, 4), corner_y=round(corner_y, 4), width=width_m, depth=depth_m,
                               leg_y=None if leg_right_m is None else round(corner_y - leg_right_m, 4)),
                plan=dict(row_centres_v=[round(v, 4) for v in rows_v], chassis_gaps=[round(g, 4) for g in gaps],
                          sideways_travel=round(travel, 4), chassis_rightmost_u=round(rightmost_chassis, 4),
                          chassis_leftmost_u=round(base_u(left_u) - CHASSIS_HALF_WIDTH_M, 4)))


def coverage(document):
    """Fraction of the area the nominal pad passes over during the wipe rows."""
    from hexfellow_deploy.trajectory import trajectory_from_spec
    pad_depth, pad_width = yaml.safe_load(ERASER.read_text())['pad_size_m']
    start = {'right': (np.r_[CARRY_POSE, 1.], np.eye(3)), 'left': (np.r_[.5059, .2453, 1.], np.eye(3))}
    trajectory = trajectory_from_spec(document, start)
    view = document['area_view']
    u = np.arange(.005, view['width'], .01)
    v = np.arange(.005, view['depth'], .01)
    covered = np.zeros((len(u), len(v)), bool)
    for label, a, b in document['stages']:
        if label.startswith('Wipe'):
            for time in np.arange(a, b, .05):
                p = trajectory.sample(time)['right'].position
                hu, hv = view['corner_y'] - p[1], p[0] - view['edge_x']
                covered |= (np.abs(u - hu)[:, None] <= pad_width / 2) & (np.abs(v - hv)[None, :] <= pad_depth / 2)
    return float(covered.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in (('width', .5), ('depth', .5), ('gap', .30), ('corner-right', 0.), ('radius', .08),
                          ('creep', .012), ('circle-time', 3.), ('max-under', .11)):
        parser.add_argument(f'--{name}', type=float, default=default)
    parser.add_argument('--leg-right', type=float, help='right leg inner face, m right of the corner')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    document = build(args.width, args.depth, args.gap, args.corner_right, args.leg_right, args.radius, args.creep,
                     args.circle_time, args.max_under)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    p = document['plan']
    print(f"area {args.width:.2f} x {args.depth:.2f} m, rows far/middle/near at {p['row_centres_v']} m in; chassis "
          f"gaps {p['chassis_gaps']} m (negative = under); {100 * p['sideways_travel']:.0f} cm sideways per row; "
          f"nominal pad coverage {100 * coverage(document):.0f}%")
    print(f"chassis spans {p['chassis_leftmost_u']:+.2f} to {p['chassis_rightmost_u']:+.2f} m of the corner: keep that "
          'clear under the table' + ('' if args.leg_right is not None else ' (right leg NOT checked: give --leg-right)'))


if __name__ == '__main__':
    main()
