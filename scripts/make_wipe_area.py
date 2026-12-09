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
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_wipe_side import ERASER, TEMPLATE, PITCH_DOWN_DEG, lift_for_table  # noqa: E402
from reach import reach_polygons_odom  # noqa: E402

FRONT_M = .309                 # chassis front ahead of the base centre
GRASP_AHEAD_M = .5659          # grasp point ahead of the base centre at mid-circle (carry .5059 + .06)
HAND_RIGHT_M = .2453           # right hand to the right of the base centre
CHASSIS_HALF_WIDTH_M = .23
CARRY_POSE = np.array([.5059, -.2453])
DROP_M, HOVER_M = .104, .05    # carry to wiping height (fixed table height); stay this much higher until at the far row
CARRY_Z_AT_LIFT_0_M = .57837   # right hand height in the carry pose with the lift at 0 (+ the lift; same as make_park.py)
DROP_RANGE_M = (.03, .20)      # how far the arm can come down from the carry pose and still wipe well
PRE_GAP_M = .10                # slide sideways at least this far back, then go straight in
APPROACH_M_S, STEP_M_S = .05, .04
LEG_CLEARANCE_M = .05
EXIT_GAP_M = .30
OUT_LIFT_M, FAR_LIFT_M = .002, .001    # the pad digs in on the outsweep and at far reach (run 180911: 2.3, 1.4 mm)
MAX_TABLE_YAW_DEG = 15.
LAB_TABLE_LEG_RIGHT_M = .86    # from the film's close-left corner, measured by hand on 2026-12-05
ROW_SPACING_M = .1125        # between circle rows: what the usual 0.5 m area's three rows use
LAB_AREA_RIGHT_M = .06         # the wipe area starts this far right of the film's close-left corner


def turn_z(yaw, xy):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def line(base, arm=(0., 0., 0.), duration=1.):
    """One move in table axes: the base by (forward, left), the hand by the same plus the arm's (x, y, z)."""
    x, y, ax, ay, az = (float(v) for v in (*base, *arm))
    duration = round(float(duration), 2)
    hand = {'type': 'line', 'by': [round(x + ax, 5), round(y + ay, 5), round(az, 5)], 'duration': duration}
    return hand, {'type': 'line', 'by': [round(x, 5), round(y, 5), 0.0], 'duration': duration}


def rotated(segment, yaw):
    """A table-axes segment in the odometry frame."""
    segment = dict(segment)
    for key in ('by', 'drift', 'toward', 'normal'):
        if key in segment:
            xy = turn_z(yaw, segment[key][:2])
            segment[key] = [round(float(xy[0]), 5), round(float(xy[1]), 5), segment[key][2]]
    if 'points' in segment:
        segment['points'] = [[round(float(c), 5) for c in (*turn_z(yaw, p[:2]), p[2])] for p in segment['points']]
    return segment


def hold(duration):
    return {'type': 'hold', 'duration': duration}, {'type': 'hold', 'duration': duration}


def table_geometry(path, yaw_correct_rad=0.):
    """(gap, corner_right, yaw, surface height, view) of a table description, from the robot at the odometry
    origin facing +x. The area's close-left corner is the table description's near-left corner.
    yaw_correct_rad turns the table about that corner (counterclockwise from above), for a sensed angle that is
    off, e.g. from tags that aren't exactly where the description puts them."""
    document = yaml.safe_load(Path(path).read_text())
    table = document['table']
    x, y, yaw = table['pose_odometry_xyyaw']
    depth, width = table['size_m']
    centre = np.array([x, y])
    corner = centre - turn_z(yaw, (1, 0)) * depth / 2 + turn_z(yaw, (0, 1)) * width / 2
    yaw += yaw_correct_rad
    n, t = turn_z(yaw, (1, 0)), turn_z(yaw, (0, 1))
    centre = corner + n * depth / 2 - t * width / 2
    at = lambda dx, dy: [round(float(v), 4) for v in centre + n * dx + t * dy]
    view = dict(table=[at(-depth / 2, width / 2), at(-depth / 2, -width / 2), at(depth / 2, -width / 2),
                       at(depth / 2, width / 2)],
                tags=[[m['id'], *at(*m['center_table_m'])] for m in document.get('markers', {}).get('corners', [])],
                tag_size=document.get('markers', {}).get('size_m', .1), height=table['surface_height_m'],
                sensed=bool(document.get('sensed')))
    return float(corner @ n) - FRONT_M, float(-(corner @ t)), float(yaw), float(table['surface_height_m']), view


def touch_drop(height_m, sensed, lift, offset, press):
    """How far the hand comes down from the carry pose to the touch height: sensed height + offset - press when the table
    is sensed and a lift is known, else the fixed calibrated drop plus the press."""
    if lift is None or not sensed or offset is None:
        return DROP_M + press, None
    touch = height_m + offset - press
    drop = CARRY_Z_AT_LIFT_0_M + lift - touch
    print(f'hand touches at {touch:.3f} m (sensed {height_m:.3f} + offset {offset:.3f} - press {press:.3f}); '
          f'comes down {100 * drop:.1f} cm from the carry pose at lift {lift:.3f} m')
    if not DROP_RANGE_M[0] <= drop <= DROP_RANGE_M[1]:
        better = touch - CARRY_Z_AT_LIFT_0_M + DROP_M
        raise SystemExit(f'That is {100 * drop:.0f} cm down from the carry pose, outside '
                         f'{100 * DROP_RANGE_M[0]:.0f}-{100 * DROP_RANGE_M[1]:.0f} cm: restart with --lift {better:.3f}')
    return drop, touch


def build(width_m=.7, depth_m=.5, gap_m=.30, corner_right_m=0., leg_right_m=None, radius_m=.08, creep_m=.03,
          circle_s=4.5, max_under_m=.11, max_sideways_m=.50, pitch_deg=PITCH_DOWN_DEG, yaw_rad=0.,
          table_view=None, out_lift_m=OUT_LIFT_M, far_lift_m=FAR_LIFT_M, drop_m=DROP_M, liftoff_m=0.,
          hover_hold_s=None, v0_m=0., rows=None, home=None, row_spacing_m=ROW_SPACING_M, hand_offset=(0., 0.), arms_up=False):
    """arms_up: the arms are already raised (a second plan, after the drive in), so the 0.30 m swing-up clearance does not apply.
    v0_m: the area's near edge is this far in from the table edge (a rectangle drawn on the sheet, not the whole
    film); rows: how many rows of circles (default: as many as the depth needs, three for the usual 0.5 m); home: (x, y, yaw)
    to return to instead of the plan start. drop_m: how far the hand comes down from the carry pose to touch the table. liftoff_m raises the pad that much
    above touch; with hover_hold_s the plan stops there for that long instead of wiping (to measure the hover)."""
    eraser = yaml.safe_load(ERASER.read_text())
    pad_depth, pad_width = eraser['pad_size_m']
    if not abs(math.degrees(yaw_rad)) <= MAX_TABLE_YAW_DEG:
        raise ValueError(f'The table is turned {math.degrees(yaw_rad):.0f} deg: square the robot to it within '
                         f'{MAX_TABLE_YAW_DEG:.0f} deg')
    if not arms_up and not gap_m - CHASSIS_HALF_WIDTH_M * abs(math.sin(yaw_rad)) >= .30 - 1e-9:
        nearest = gap_m - CHASSIS_HALF_WIDTH_M * abs(math.sin(yaw_rad))
        raise ValueError(f'The base front must start at least 0.30 m from the table at its nearer front corner (now '
                         f'{nearest:.3f} m): the arms swing up from hanging during the carry. Move back, or give --gap')
    if not 40 <= pitch_deg <= 52:
        raise ValueError(f'--pitch {pitch_deg:.1f} is outside 40 to 52 deg below horizontal (the wrist limits)')
    if not .02 <= radius_m <= .10:
        raise ValueError('--radius must be 0.02 to 0.10 m')
    reach = radius_m + pad_depth / 2
    if rows is None:
        rows = 1 if depth_m <= 2 * reach + 1e-9 else math.ceil((depth_m - 2 * reach) / row_spacing_m - 1e-9) + 1
    if rows == 1:
        rows_v = [depth_m / 2]
    else:
        rows_v = [float(v) for v in np.linspace(depth_m - reach, reach, rows)]              # far row first, near row last
    gaps = [GRASP_AHEAD_M - FRONT_M - (v0_m + v) for v in rows_v]
    if gaps[0] < -max_under_m - 1e-9:
        raise ValueError(f'The far row needs the chassis {-gaps[0] * 100:.1f} cm under the table, more than '
                         f'{max_under_m * 100:.0f} cm: use a smaller --depth or a bigger --radius')
    if rows > 1 and (rows_v[0] - rows_v[1]) > 2 * reach + 1e-9:
        raise ValueError(f'{rows} rows leave gaps at this depth and radius')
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

    position = np.array([forward(PRE_GAP_M), left(base_u(left_u))])    # table axes, from the start
    arm_x = GRASP_AHEAD_M - radius_m - CARRY_POSE[0]                     # circles start on their near side
    # One motion: drive (and turn) to face the table while the wrist turns and the arm comes partway down.
    shift = turn_z(yaw_rad, position)
    carried = turn_z(yaw_rad, CARRY_POSE) - CARRY_POSE + turn_z(yaw_rad, (arm_x, 0.)) - np.asarray(hand_offset, float)   # hand_offset: starts held back
    rotation = Rotation.from_euler('z', yaw_rad) * Rotation.from_euler('y', pitch_deg, degrees=True)
    vector = rotation.as_rotvec()
    duration = round(float(max(8., np.linalg.norm(position) / APPROACH_M_S, abs(math.degrees(yaw_rad)) / 4.)), 2)
    hand = {'type': 'line', 'by': [round(float(shift[0] + carried[0]), 5), round(float(shift[1] + carried[1]), 5),
                                   round(-(drop_m - HOVER_M), 5)],
            'rotate': {'axis': [round(float(v), 6) for v in vector / np.linalg.norm(vector)],
                       'angle_deg': round(float(np.degrees(np.linalg.norm(vector))), 4)},
            'duration': duration}
    body = {'type': 'line', 'by': [round(float(shift[0]), 5), round(float(shift[1]), 5), 0.0], 'duration': duration}
    if abs(yaw_rad) > 1e-6:
        body['rotate'] = {'axis': [0, 0, 1], 'angle_deg': round(math.degrees(yaw_rad), 4)}
    add('Approach: drive to face the table, turn wrist', hold(1.), (hand, body))
    first_move = len(moves)
    into = forward(gaps[0]) - position[0]
    add(f'Go straight in, {-gaps[0] * 100:.0f} cm under the edge', line((into, 0.), duration=max(3., abs(into) / APPROACH_M_S)),
        hold(2.), line((0., 0.), (0., 0., -HOVER_M - far_lift_m + liftoff_m), 2.5), hold(.5))
    u = left_u
    if hover_hold_s is not None:
        add(f'Hover {100 * liftoff_m:.1f} cm above touch: measure the pad', hold(hover_hold_s))
    for index, gap in enumerate(gaps if hover_hold_s is None else ()):
        name = ('far', 'middle', 'near')[index] if rows == 3 else f'{index + 1} of {rows}'
        target = right_u if index % 2 == 0 else left_u
        drift = [0.0, round(float(-(target - u)), 5), 0.0]
        circle = dict(type='circle', normal=[0, 0, 1], toward=[1, 0, 0], turns=turns, ramp=1.5,
                      duration=round(turns * circle_s, 2), drift=drift)
        # A slightly tilted circle: higher on the outsweep (its right half) and at far reach.
        far, out = far_lift_m / radius_m, out_lift_m / radius_m
        tilted = dict(circle, normal=[round(-far, 6), round(out, 6), 1], toward=[1, 0, round(far, 6)])
        add(f'Wipe {name} row ({"rightward" if target > u else "leftward"})',
            (dict(tilted, radius=radius_m), dict(circle, radius=1e-6)))
        u = target
        if index < rows - 1:
            step = gap - gaps[index + 1]                                   # negative: backing out
            add('Step out to the next row', hold(.5), line((step, 0.), duration=max(3., abs(step) / STEP_M_S)), hold(.5))
    back = gaps[0 if hover_hold_s is not None else -1] - EXIT_GAP_M
    add('Lift off and back away', hold(1.), line((0., 0.), (0., 0., .08), 2.),
        line((back, 0.), duration=max(4., abs(back) / APPROACH_M_S)), hold(2.))

    moves[first_move:] = [(rotated(h, yaw_rad), rotated(b, yaw_rad)) for h, b in moves[first_move:]]

    end = sum((np.array(b['by'][:2]) for _, b in moves if 'by' in b), np.zeros(2)) + sum(
        (np.array(b['drift'][:2]) for _, b in moves if 'drift' in b), np.zeros(2))
    hx, hy, hyaw = home or (0., 0., 0.)
    delta = (Rotation.from_euler('z', hyaw) * (Rotation.from_euler('z', yaw_rad) * Rotation.from_euler('y', pitch_deg, degrees=True)).inv()).as_rotvec()
    duration = round(float(max(8., np.linalg.norm(end - [hx, hy]) / APPROACH_M_S, abs(math.degrees(hyaw - yaw_rad)) / 4.)), 2)
    carried_home = turn_z(hyaw, CARRY_POSE) - CARRY_POSE
    hand = {'type': 'line', 'to': [round(float(hx + carried_home[0] - hand_offset[0]), 5), round(float(hy + carried_home[1] - hand_offset[1]), 5), 0.0],
            'duration': duration}
    if np.linalg.norm(delta) > 1e-9:
        hand['rotate'] = {'axis': [round(float(v), 6) for v in delta / np.linalg.norm(delta)],
                          'angle_deg': round(float(np.degrees(np.linalg.norm(delta))), 4)}
    body = {'type': 'line', 'to': [round(float(hx), 5), round(float(hy), 5), 0.0], 'duration': duration}
    if abs(hyaw - yaw_rad) > 1e-6:
        body['rotate'] = {'axis': [0, 0, 1], 'angle_deg': round(math.degrees(hyaw - yaw_rad), 4)}
    add('Return to the start, then arms down', (hand, body), hold(1.))

    template = yaml.safe_load(TEMPLATE.read_text())
    options = {k: v for k, v in template['options'].items() if not k.startswith('base_reference')}
    options.update(base_reference_cost=1000, base_reference_yaw_cost=500)
    n, r = turn_z(yaw_rad, (1, 0)), turn_z(yaw_rad, (0, -1))
    corner = n * (gap_m + FRONT_M) + r * corner_right_m
    at = lambda u, v: [round(float(c), 4) for c in corner + r * u + n * (v + v0_m)]
    view = dict(table_view or {}, area=[at(0, 0), at(width_m, 0), at(width_m, depth_m), at(0, depth_m)],
                corner=at(0, 0), right=[round(float(c), 6) for c in r], inward=[round(float(c), 6) for c in n],
                width=width_m, depth=depth_m, leg=None if leg_right_m is None else at(leg_right_m, .02))
    if view.get('table'):
        sheet = dict(view, corner=[round(float(c), 4) for c in corner])      # u, v from the table edge, not from the area
        view['reach'] = reach_polygons_odom(sheet, leg_right_m, max_under_m)
    return dict(name=f'wipe_area_{width_m:.2f}x{depth_m:.2f}', frame='start',
                hands={'right': [hand for hand, _ in moves], 'left': 'hold'}, base=[base for _, base in moves],
                options=options, stages=stages, area_view=view, park=True,
                plan=dict(row_centres_v=[round(v, 4) for v in rows_v], chassis_gaps=[round(g, 4) for g in gaps],
                          sideways_travel=round(travel, 4), chassis_rightmost_u=round(rightmost_chassis, 4),
                          chassis_leftmost_u=round(base_u(left_u) - CHASSIS_HALF_WIDTH_M, 4),
                          start_gap=round(gap_m, 4), start_corner_right=round(corner_right_m, 4),
                          table_yaw_deg=round(math.degrees(yaw_rad), 2)))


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
                p = trajectory.sample(time)['right'].position[:2] - view['corner']
                hu, hv = p @ view['right'], p @ view['inward']
                covered |= (np.abs(u - hu)[:, None] <= pad_width / 2) & (np.abs(v - hv)[None, :] <= pad_depth / 2)
    return float(covered.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    wipe = yaml.safe_load(ERASER.read_text()).get('wipe', {})
    for name, default in (('width', .7), ('depth', .5), ('gap', .30), ('corner-right', 0.), ('radius', .08),
                          ('creep', .03), ('circle-time', 4.5), ('max-under', .11), ('pitch', wipe.get('pitch_deg', PITCH_DOWN_DEG)),
                          ('out-lift', OUT_LIFT_M), ('far-lift', FAR_LIFT_M)):
        parser.add_argument(f'--{name}', type=float, default=default)
    parser.add_argument('--leg-right', type=float, default=LAB_TABLE_LEG_RIGHT_M,
                        help='right leg inner face, m right of the corner (default: the lab table)')
    parser.add_argument('--table-file', help='sensed or nominal table description: sets --gap, --corner-right and the '
                                             'table yaw, and draws the table and tags')
    parser.add_argument('--yaw', type=float, default=0., help='table turn seen from above, deg, counterclockwise positive '
                                                          '(5 deg clockwise is -5); ignored with --table-file')
    parser.add_argument('--yaw-correct', type=float, default=0.,
                        help='with --table-file, turn the sensed table about the area corner, deg counterclockwise')
    parser.add_argument('--area-right', type=float, default=LAB_AREA_RIGHT_M,
                        help="shift the area right of the film's close-left corner, m")
    parser.add_argument('--lift', type=float, help='the lift height the run holds (m). With a sensed table this sets how far '
                        'the hand comes down: sensed height + --height-offset - --press, instead of a fixed drop')
    parser.add_argument('--height-offset', type=float, default=wipe.get('height_offset_m'),
                        help='hand (grasp point) height above the sensed surface when the pad just touches, m')
    parser.add_argument('--press', type=float, default=wipe.get('press_m', 0.), help='go this far past touch, m')
    parser.add_argument('--liftoff', type=float, default=0., help='raise the pad this far above touch, m (hover test)')
    parser.add_argument('--hover-hold', type=float, help='stop at the first row at --liftoff for this many seconds and do '
                                                         'not wipe: measure the pad edges, then scripts/hover_calibrate.py')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    gap, corner_right, yaw, view = args.gap, args.corner_right, math.radians(args.yaw), None
    drop = DROP_M + args.press       # unsensed table: the calibrated touch at the lift chosen for its height, then press
    if args.table_file:
        gap, corner_right, yaw, height, view = table_geometry(args.table_file, math.radians(args.yaw_correct))
        print(f"table from {args.table_file} ({'sensed' if view['sensed'] else 'NOMINAL, not sensed'}): surface "
              f'{height:.3f} m, near edge {gap:.2f} m ahead of the base front, corner {-corner_right:+.2f} m left, '
              f'turned {math.degrees(yaw):+.1f} deg')
        drop, _ = touch_drop(height, view['sensed'], args.lift, args.height_offset, args.press)
    corner_right += args.area_right
    leg_right = None if args.leg_right is None else args.leg_right - args.area_right   # from the area corner
    document = build(args.width, args.depth, gap, corner_right, leg_right, args.radius, args.creep,
                     args.circle_time, args.max_under, pitch_deg=args.pitch, yaw_rad=yaw, table_view=view,
                     out_lift_m=args.out_lift, far_lift_m=args.far_lift, drop_m=drop, liftoff_m=args.liftoff,
                     hover_hold_s=args.hover_hold)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    p = document['plan']
    print(f"area {args.width:.2f} x {args.depth:.2f} m, rows far/middle/near at {p['row_centres_v']} m in; chassis "
          f"gaps {p['chassis_gaps']} m (negative = under); {100 * p['sideways_travel']:.0f} cm sideways per row; "
          f"nominal pad coverage {100 * coverage(document):.0f}%")
    print(f"chassis spans {p['chassis_leftmost_u']:+.2f} to {p['chassis_rightmost_u']:+.2f} m of the corner: keep that "
          'clear under the table' + ('' if args.leg_right is not None else ' (right leg NOT checked: give --leg-right)'))


if __name__ == '__main__':
    main()
