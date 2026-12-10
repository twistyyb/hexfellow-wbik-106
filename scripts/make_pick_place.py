"""Pick an object with the left UMI gripper and put it back, the right arm held in its carry pose.

A gripper test on the robot without the wipe. With --table (the sensed table description), the base drives in to
where the left hand reaches the object comfortably, its front at least 5 cm from the table edge (up to 11 cm under
it, clear of the legs, for an object out of reach otherwise), after the carry startup has raised the arms; it drives
back out to the start before the run ends, so the arms go limp clear of the table. Without --table the base stays parked. Then the left gripper, open, comes over the object tilted --tilt deg
away from the robot, slides along its own axis onto it, closes, lifts --lift-by, holds --hold-s, lowers it to 5 mm
above where it stood, opens, backs off straight up and returns to its carry pose. Gripper tags as
scripts/make_pick_wipe.py, for scripts/umi_pick.py. Start the robot square to the table, its front at least 0.30 m
from the edge: the arms swing up through that space during the carry startup.

  .venv/bin/python scripts/make_pick_place.py --object-yaml runs/detected_object.yaml --table runs/sensed_table.yaml --table-height 0.739 --output runs/pick_place.yaml
  .venv/bin/python scripts/make_pick_place.py --object 0.75 0.22 --object-height 0.09 --table-height 0.739 --output runs/pick_place.yaml
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pick_wipe as pw  # noqa: E402
import make_wipe_side as wipe  # noqa: E402
from make_wipe_area import CHASSIS_HALF_WIDTH_M, FRONT_M, LAB_TABLE_LEG_RIGHT_M, LEG_CLEARANCE_M  # noqa: E402

SETTLE_S = 6.
START_GAP_M, END_GAP_M = .30, .05       # base front to the table edge: at the carry startup, after driving in
REACH_AHEAD_M, REACH_BESIDE_M = .55, -.03   # object from the left shoulder after driving in (the robot pick, 2026-12-08)
MAX_REACH_AHEAD_M = .62   # past this the corrected target is out of reach: 0.71 m tracked 66 mm short in sim
MAX_YAW_DEG = 10.
MAX_UNDER_M = .11   # chassis front under the table edge, only for an object out of reach otherwise: the lift column
#   stays 3 cm off the edge (docs/TABLE_APPROACH_PLAN.md, scripts/make_wipe_area.py)
DEPTH_M = .02    # fingertip centre below the top: at 1 cm the tube slipped out of the grip (2026-12-08)
HAND_CORRECTION_M = (.06, .076)   # forward, up: the left hand landed 6 cm short and 7.6 cm low of the model at the
#   75 deg hover, lift 0.365 (ruler, 2026-12-08 23:47; robot_sensed_area_20261208_234556)
TILT_DEG = 75.   # nearly level: tracks 1.5 mm in sim (50 deg: 17 mm sag), housing 4.8 cm over the table at 2 cm depth


def approach(table, top, lift_m, slide_left_m=0.):
    """(forward, left) base drive in m, from a table description in the odometry frame and the object's top centre.
    The base front stops END_GAP_M short of the table edge, or goes up to MAX_UNDER_M under it when the object is out of
    reach otherwise; then the chassis, also after sliding slide_left_m further left, stays clear of the right leg
    (LAB_TABLE_LEG_RIGHT_M from the described table's near-left corner) and right of that corner (left leg not measured)."""
    pose, (depth, width) = table['table']['pose_odometry_xyyaw'], table['table']['size_m']
    if abs(math.degrees(pose[2])) > MAX_YAW_DEG:
        raise ValueError(f'the table is turned {math.degrees(pose[2]):+.1f} deg: square the robot to it (within '
                         f'{MAX_YAW_DEG:g} deg)')
    c, s = math.cos(pose[2]), math.sin(pose[2])
    edge_ahead = (pose[0] * c + pose[1] * s - depth / 2) / c        # the near edge, straight ahead of the base centre
    gap = edge_ahead - FRONT_M - CHASSIS_HALF_WIDTH_M * abs(s / c)  # from the nearer front corner
    if gap < START_GAP_M:
        raise ValueError(f'the base front is {gap:.2f} m from the table edge: start it at least {START_GAP_M} m back')
    left = float(top[1] - pw.carry_pose(lift_m)[0][1] - REACH_BESIDE_M)
    forward = min(max(top[0] - REACH_AHEAD_M, 0.), gap - END_GAP_M)
    if top[0] - forward <= MAX_REACH_AHEAD_M:
        return float(forward), left
    forward = min(top[0] - REACH_AHEAD_M, gap + MAX_UNDER_M)
    if top[0] - forward > MAX_REACH_AHEAD_M:
        raise ValueError(f'the object is {top[0] - forward - MAX_REACH_AHEAD_M + .005:.2f} m too far in for the left hand '
                         f'with the chassis {MAX_UNDER_M} m under the table: move it closer to the near edge')
    across = lambda x, y: -x * s + y * c                             # toward the table's left
    under_from = across(forward, left) * gap / forward              # where the front passes the edge on the way in
    half = CHASSIS_HALF_WIDTH_M * c + FRONT_M * abs(s)
    rightmost = min(under_from, across(forward, left)) - half
    leftmost = max(under_from, across(forward, left)) + slide_left_m * c + half
    corner = across(*pose[:2]) + width / 2
    leg = corner - LAB_TABLE_LEG_RIGHT_M + LEG_CLEARANCE_M
    if leftmost - rightmost > corner - leg:
        raise ValueError(f'the object needs the chassis {forward - gap:.2f} m under the table, where it would sweep '
                         f"{leftmost - rightmost:.2f} m sideways: more than the {corner - leg:.2f} m between the right "
                         "leg and the table's near-left corner (the left leg isn't measured)")
    if rightmost < leg:
        raise ValueError(f'the object needs the chassis {forward - gap:.2f} m under the table, where it would come '
                         f'within {LEG_CLEARANCE_M} m of the right leg: move it {leg - rightmost + .005:.2f} m left')
    if leftmost > corner:
        raise ValueError(f'the object needs the chassis {forward - gap:.2f} m under the table, where it would pass the '
                         f"table's near-left corner (the left leg isn't measured): move it {leftmost - corner + .005:.2f} m "
                         'right')
    return float(forward), left


def build(object_top, lift_m, drive_xy=(0., 0.), tilt_deg=TILT_DEG, depth_m=DEPTH_M, correction_m=HAND_CORRECTION_M,
          lift_by_m=pw.LIFT_M, hold_s=10., table_height_m=None, grip_max_s=120.):
    """object_top: the object's top centre (odometry frame, m). drive_xy: base drive in before the pick and back out
    after. table_height_m: for the clearance check only."""
    top = np.asarray(object_top, float)
    side = np.array([0., drive_xy[1], 0.])
    home, grasp, rotate, unrotate, pad = pw.grasp_plan(top - side, lift_m, drive_xy[0], tilt_deg, depth_m, table_height_m)
    home, pad = home + side, pad + side + [correction_m[0], 0., correction_m[1]]   # aim where the real hand lands
    place = pad + [0., 0., pw.PLACE_ABOVE_M]
    drive_s = round(max(4., math.hypot(*drive_xy) / wipe.APPROACH_SPEED_M_S), 1)
    drive_in = [pw._hold(2.), dict(type='line', by=[drive_xy[0], drive_xy[1], 0.], duration=drive_s)]
    drive_out = [dict(type='line', by=[-drive_xy[0], -drive_xy[1], 0.], duration=drive_s), pw._hold(2.)]
    left = drive_in + [pw._hold(SETTLE_S),
                       pw._to(pad - pw.HOVER_M * grasp[:, 2], pw.APPROACH_S, rotate, gripper='open'),
                       pw._to(pad, pw.DESCEND_S),
                       pw._hold(pw.CLOSE_S, gripper='close'),
                       dict(type='line', by=[0., 0., lift_by_m], duration=pw.LIFT_S),
                       pw._hold(hold_s),
                       pw._to(place, pw.LIFT_S),
                       pw._hold(pw.RELEASE_S, gripper='open'),
                       dict(type='line', by=[0., 0., pw.BACK_OFF_M], duration=pw.BACK_OFF_S),
                       pw._to(home, pw.HOME_S, unrotate)] + drive_out
    document = wipe.build(0., -.40)
    middle = pw._duration(left) - pw._duration(drive_in) - pw._duration(drive_out)
    document['hands'] = dict(right=drive_in + [pw._hold(middle)] + drive_out, left=left)
    document['frame'] = 'world'
    document['options'].update(idle_arm='trajectory', base_reference_sideways_only=False)
    marks = [round(float(t), 3) for t in np.cumsum([0.] + [s['duration'] for s in left])]
    document['stages'] = [['Drive in', 0., marks[2]],
                          ['Settle', marks[2], marks[3]],
                          ['Pick: left gripper over the object, down, close, lift', marks[3], marks[7]],
                          ['Hold the object up', marks[7], marks[8]],
                          ['Place: down, open, back off, left hand home', marks[8], marks[12]],
                          ['Drive back out to the start', marks[12], marks[14]]]
    document['name'] = f'pick_place_drive{drive_xy[0]:.2f}_{drive_xy[1]:+.2f}'
    document['pick'] = dict(object_top_m=[round(float(v), 4) for v in top], lift_m=lift_m, grip_max_s=grip_max_s,
                            table_height_m=table_height_m, tilt_deg=tilt_deg,
                            drive_xy_m=[round(float(v), 4) for v in drive_xy])
    span = pw.contact_span(document)
    if span > grip_max_s - pw.GRIP_SPARE_S:
        raise ValueError(f'the object is held {span:.0f} s, over grip_max_s {grip_max_s:g} - {pw.GRIP_SPARE_S:g} s')
    document['pick']['contact_s'] = round(span, 1)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--object-yaml', help="scripts/detect_object_zed.py's output (grasp_point_odometry_m)")
    where.add_argument('--object', type=float, nargs=2, metavar=('X', 'Y'),
                       help='object centre from the base centre: ahead, left (m, tape measure)')
    parser.add_argument('--table', help="scripts/sense_table_zed.py's output: drive in to reach the object")
    parser.add_argument('--object-height', type=float, help="object top above the table, m (default: --object-yaml's "
                        "object_top_m, else the bottle's 0.215)")
    parser.add_argument('--table-height', type=float, required=True, help='tabletop above the floor, m')
    parser.add_argument('--lift', type=float, help='lift for the run (default: from the table height, as make_pick_wipe)')
    parser.add_argument('--tilt', type=float, default=TILT_DEG)
    parser.add_argument('--depth', type=float, default=DEPTH_M, help='fingertip centre below the object top, m')
    parser.add_argument('--lift-by', type=float, default=pw.LIFT_M, help='how far the object is lifted, m')
    parser.add_argument('--hold-s', type=float, default=10.)
    parser.add_argument('--correction', type=float, nargs=2, default=HAND_CORRECTION_M, metavar=('FORWARD', 'UP'),
                        help='aim the left hand this much further forward and higher than the model, m (measured on a hover)')
    parser.add_argument('--grip-max-s', type=float, default=120.)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    if a.object_yaml:
        detected = yaml.safe_load(Path(a.object_yaml).read_text())
        top = detected['grasp_point_odometry_m']
        if a.object_height:
            top = [top[0], top[1], a.table_height + a.object_height]
    else:
        top = [*a.object, a.table_height + (a.object_height or pw.BOTTLE_TOP_M)]
    lift = a.lift if a.lift is not None else wipe.lift_for_table(a.table_height)[0]
    drive = approach(yaml.safe_load(Path(a.table).read_text()), top, lift) if a.table else (0., 0.)
    document = build(top, lift, drive, a.tilt, a.depth, tuple(a.correction), a.lift_by, a.hold_s, table_height_m=round(a.table_height, 4),
                     grip_max_s=a.grip_max_s)
    Path(a.output).write_text(yaml.safe_dump(document, sort_keys=False))
    events = ', '.join(f'{kind} at {t:.1f} s' for t, kind in pw.gripper_events(document))
    print(f'pick at {np.round(top, 3).tolist()} (odometry), base drives {drive[0]:.2f} m in and {drive[1]:+.2f} m left '
          f'and back; lift {lift} m, tilt {a.tilt:g} deg, fingertips {100 * a.depth:.1f} cm below the top; '
          f'{document["stages"][-1][2]:.0f} s in all; gripper {events}')
    print(f'fingertip centre {100 * (top[2] - a.depth - a.table_height):.1f} cm above the table at the grasp')
    print(f'run: scripts/robot_run.sh sim|robot {a.output} --lift {lift}')


if __name__ == '__main__':
    main()
