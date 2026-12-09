"""Pick an object with the left UMI gripper, wipe one table side toward it with the right hand, put it back.

One trajectory for both hands, in the odometry frame (frame: world; the base pose when the run starts), so the
object position from scripts/detect_object_zed.py (or a tape measure from the base centre) is used as it is:

  approach   both hands ride the base forward to the table (scripts/make_wipe_side.py's approach)
  pick       the right hand holds; the left gripper, open, comes over the object tilted --tilt deg away from the
             robot, slides along its own axis onto the top, closes, lifts and moves a little further out
  wipe       the right hand wipes --right m toward the left (negative), the base sliding with it; the left hand
             rides along with the base, holding the object
  shift      the right hand lifts off and slides back, so the base backs up to where the pick was made
  place      the left hand lowers the object straight down to 5 mm above where it stood, opens, backs off straight
             up and returns to its carry pose

Gripper events are tags on left segments (`gripper: open|close`, ignored by the trajectory parser), read by
scripts/umi_pick.py. The time from close to open must fit the driver's grip mode limit with 15 s to spare.

  .venv/bin/python scripts/make_pick_wipe.py --object-yaml runs/detected_object.yaml --forward 0.30 --output runs/pick.yaml
  .venv/bin/python scripts/make_pick_wipe.py --object 0.85 0.25 --table-height 0.75 --forward 0.30 --output runs/pick.yaml
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_wipe_side as wipe  # noqa: E402
from hexfellow_deploy.wiping.pickup import grasp_rotation  # noqa: E402

CARRY = wipe.ROOT / 'configs/hardware/keyboard_carry_ik.yaml'
FINGERTIP_IN_PAD_M = np.array([0.0197, 0., 0.066])   # 003L closed-fingertip centre in the runtime's pad frame
BOTTLE_TOP_M, GRASP_DEPTH_M = .215, .009
TALL_TILT_DEG, LOW_TILT_DEG = 75., 50.    # pointing steeper down runs the wrist (J6) into its limit (sim, 2026-12-05)
HOUSING_DROP_90_M = .055   # gripper housing below the fingertips at 90 deg tilt, none at 50 (UMI CAD: 2.2 cm at 75, 5.4 at 90)
APPROACH_S, HOVER_M, DESCEND_S, CLOSE_S = 5., .10, 3., 2.
LIFT_S, LIFT_M, STOW_S, STOW_OUT_M = 3., .08, 3., .05
PLACE_ABOVE_M, PLACE_HOVER_M, RELEASE_S, BACK_OFF_M, BACK_OFF_S, HOME_S = .005, .05, 2., .10, 3., 6.
RIGHT_LIFT_M, RIGHT_LIFT_S, SHIFT_SPEED_M_S = .08, 2., .05
RIGHT_HOVER_M, RIGHT_LOWER_S, INWARD_S = .05, 2.5, 3.    # with right_drop_m: approach this far above touch, then lower (as make_wipe_area)
GRIP_SPARE_S = 15.


def carry_pose(lift_m):
    """Left pad pose of the carry startup at this lift (odometry frame, base at the origin)."""
    document = yaml.safe_load(CARRY.read_text())
    tcp = document['stages'][-1]['left']['tcp']
    position = np.array(tcp['position_m']) + [0., 0., lift_m - document['lift_m']]
    return position, Rotation.from_quat(tcp['quaternion_xyzw']).as_matrix()


def gripper_events(document):
    """[(trajectory time, 'open' | 'close')] from the left segments' gripper tags."""
    events, t = [], 0.
    left = (document.get('hands') or {}).get('left', 'hold')
    if isinstance(left, str):        # 'hold': no gripper job (the approach plan of a two-plan run)
        return events
    for segment in left:
        if 'gripper' in segment:
            events.append((round(t, 3), segment['gripper']))
        t += segment['duration']
    return events


def contact_span(document):
    """Seconds from the close to the following open."""
    events = gripper_events(document)
    close = next(t for t, kind in events if kind == 'close')
    return next(t for t, kind in events if kind == 'open' and t > close) - close


def _split(segments, at_s):
    t = 0.
    for i, segment in enumerate(segments):
        if t >= at_s - 1e-9:
            return segments[:i], segments[i:]
        t += segment['duration']
    return segments, []


def _duration(segments):
    return sum(s['duration'] for s in segments)


def _hold(seconds, **tags):
    return dict(type='hold', duration=round(seconds, 3), **tags)


def _to(position, seconds, rotation=None, **tags):
    segment = dict(type='line', to=[round(float(v), 4) for v in position], duration=seconds, **tags)
    if rotation is not None:
        segment['rotate'] = rotation
    return segment


def _ride_along(strokes):
    """Left segments that move sideways as the right hand creeps, stroke by stroke (or circle by circle)."""
    out = []
    for s in strokes:
        if s['type'] == 'circle':
            step = s['drift'][1] / s['turns']
            out += [dict(type='line', by=[0., round(step, 5), 0.], duration=round(s['duration'] / s['turns'], 4))
                    for _ in range(s['turns'])]
        elif s['type'] == 'line' and abs(s['by'][1]) > 0:
            out.append(dict(type='line', by=[0., s['by'][1], 0.], duration=s['duration']))
        else:
            out.append(_hold(s['duration']))
    return out


def grasp_plan(top, lift_m, forward_m, tilt_deg, depth_m, table_height_m=None):
    """(left carry home, grasp rotation, rotate and unrotate from the carry pose, pad position at the grasp) for an
    object top centre, with the base forward_m from the start."""
    if not 20 <= tilt_deg <= 75:
        raise ValueError('--tilt must be 20 to 75 deg')
    drop = HOUSING_DROP_90_M * max(0., (tilt_deg - 50.) / 40.)
    if drop and table_height_m is not None and top[2] - depth_m - table_height_m < drop + .02:
        raise ValueError(f'--tilt {tilt_deg:g} puts the gripper housing about {100 * drop:.0f} cm below the '
                         'fingertips, within 2 cm of the table: tilt less or grip higher')
    home, carry_rotation = carry_pose(lift_m)
    home = home + [forward_m, 0., 0.]
    shoulder = np.array([forward_m, home[1], 0.])
    reach_dir = top - shoulder
    if not (.30 <= reach_dir[0] <= .80 and -.20 <= reach_dir[1] <= .35):
        raise ValueError(f'object {top[:2].round(3).tolist()} is {reach_dir[0]:.2f} m ahead of and {reach_dir[1]:+.2f} m '
                         'beside the left shoulder after the approach: keep it 0.30-0.80 m ahead, -0.20 to +0.35 m beside')
    across = math.atan2(reach_dir[0], -reach_dir[1])    # jaw axis across the reach, the fingers tilted away
    grasp = grasp_rotation(across, reach_dir, carry_rotation[:, 1], np.eye(3), tilt_deg)
    turn = pin.log3(grasp @ carry_rotation.T)
    rotate, unrotate = ({'axis': [round(float(v), 5) for v in turn / np.linalg.norm(turn)],
                         'angle_deg': round(sign * math.degrees(np.linalg.norm(turn)), 3)} for sign in (1, -1))
    pad = top - [0., 0., depth_m] - grasp @ FINGERTIP_IN_PAD_M
    return home, grasp, rotate, unrotate, pad


def build(object_top, lift_m, forward_m, right_m=-.40, creep_m=.025, pitch_deg=wipe.PITCH_DOWN_DEG,
          pattern='zigzag', radius_m=wipe.CIRCLE_RADIUS_M, circle_s=wipe.CIRCLE_S, tilt_deg=TALL_TILT_DEG,
          depth_m=GRASP_DEPTH_M, table_height_m=None, grip_max_s=120., lateral_m=0., correction_m=(0., 0.),
          drive_back=False, right_drop_m=None, right_inward_m=0.):
    """object_top: the object's top centre (odometry frame, m). table_height_m: for the clearance check only.
    lateral_m: the base also slides this far left on the way in. correction_m: (forward, up) added to the left hand's
    pick and place targets, measured on the robot. drive_back: return the base to the start at the end. right_drop_m: how far the right hand comes down from the carry pose
    to touch (make_wipe_area.touch_drop, today's eraser calibration); it then comes in 5 cm higher and lowers onto the
    table just before the strokes. right_inward_m: the right hand moves this far left (toward the left hand) before it
    lowers, to keep the eraser on the sheet."""
    if right_m >= 0:
        raise ValueError('--right must be negative: the right hand wipes toward the left hand and the object')
    top = np.asarray(object_top, float)
    document = wipe.build(forward_m, right_m, creep_m, pitch_deg, pattern, radius_m, circle_s)
    stage = {label.split(':')[0].split(' ')[0]: (a, b) for label, a, b in document['stages']}
    held_from, (reach_from, wipe_from) = stage['Approach'][1], stage['Reach']
    drive, rest = _split(document['hands']['right'], held_from)
    _, rest = _split(rest, reach_from - held_from)
    reach, strokes = _split(rest, wipe_from - reach_from)

    side = np.array([0., lateral_m, 0.])
    home, grasp, rotate, unrotate, pad = grasp_plan(top - side, lift_m, forward_m, tilt_deg, depth_m, table_height_m)
    home, pad = home + side, pad + side + [correction_m[0], 0., correction_m[1]]
    place = pad + [0., 0., PLACE_ABOVE_M]
    drive = [drive[0], dict(drive[1], by=[drive[1]['by'][0], lateral_m, drive[1]['by'][2]])] + drive[2:]
    lower = [dict(type='line', by=[0., round(right_inward_m, 5), 0.], duration=INWARD_S)] if right_inward_m else []
    if right_drop_m is not None:
        drive[1]['by'][2] = round(-(right_drop_m - RIGHT_HOVER_M), 5)
        lower += [dict(type='line', by=[0., 0., -RIGHT_HOVER_M], duration=RIGHT_LOWER_S)]

    left = [_hold(drive[0]['duration']), dict(type='line', by=[forward_m, lateral_m, 0.], duration=drive[1]['duration']),
            _hold(wipe.SETTLE_S)]
    pick_from = _duration(left)
    left += [_to(pad - HOVER_M * grasp[:, 2], APPROACH_S, rotate, gripper='open'),
             _to(pad, DESCEND_S),
             _hold(CLOSE_S, gripper='close'),
             dict(type='line', by=[0., 0., LIFT_M], duration=LIFT_S),
             dict(type='line', by=[STOW_OUT_M, 0., 0.], duration=STOW_S)]
    pick_s = _duration(left) - pick_from
    left += [_hold(_duration(reach) + _duration(lower))] + _ride_along(strokes)
    shift_s = round(max(6., abs(right_m) / SHIFT_SPEED_M_S), 1)
    left += [_hold(RIGHT_LIFT_S), dict(type='line', by=[0., right_m, 0.], duration=shift_s), _hold(wipe.SETTLE_S)]
    place_from = _duration(left)
    left += [_to(place + [0., 0., PLACE_HOVER_M], APPROACH_S),
             _to(place, DESCEND_S),
             _hold(RELEASE_S, gripper='open'),
             dict(type='line', by=[0., 0., BACK_OFF_M], duration=BACK_OFF_S),
             _to(home, HOME_S, unrotate)]
    right = drive + [_hold(wipe.SETTLE_S + pick_s)] + reach + lower + strokes + [
        dict(type='line', by=[0., 0., RIGHT_LIFT_M], duration=RIGHT_LIFT_S),
        dict(type='line', by=[0., right_m, 0.], duration=shift_s)]
    placed = max(_duration(left), _duration(right))
    left.append(_hold(placed - _duration(left)))
    right.append(_hold(placed - _duration(right)))
    if drive_back:
        back_s = round(max(8., math.hypot(forward_m, lateral_m) / wipe.APPROACH_SPEED_M_S), 1)
        for hand in (left, right):
            hand.append(dict(type='line', by=[-forward_m, -lateral_m, 0.], duration=back_s))
    end = max(_duration(left), _duration(right)) + 2.
    left.append(_hold(end - _duration(left)))
    right.append(_hold(end - _duration(right)))
    document['hands'] = dict(right=right, left=left)
    if drive_back:     # an explicit base path: the hand-path reference holds the forward position after 9 s
        wipe_at = _duration(drive[:2])
        document['base'] = ([drive[0], dict(type='line', by=[forward_m, lateral_m, 0.], duration=drive[1]['duration']),
                              _hold(pick_from + pick_s + _duration(reach) + _duration(lower) - wipe_at)] + _ride_along(strokes)
                             + [_hold(RIGHT_LIFT_S), dict(type='line', by=[0., right_m, 0.], duration=shift_s)])
        document['base'] += [_hold(placed - _duration(document['base'])),
                             dict(type='line', by=[-forward_m, -lateral_m, 0.], duration=back_s), _hold(2.)]
    document['frame'] = 'world'
    document['options']['idle_arm'] = 'trajectory'
    wipe_start = pick_from + pick_s + _duration(reach) + _duration(lower)
    wipe_end = wipe_start + _duration(strokes)
    document['stages'] = [['Approach table: drive forward, turn wrist, lower', 0.0, held_from],
                          ['Settle at the table', held_from, pick_from],
                          ['Pick: left gripper over the object, down, close, lift', pick_from, pick_from + pick_s],
                          ['Reach to the start position', pick_from + pick_s, wipe_start],
                          [f'Wipe: {pattern} toward the left, holding the object', wipe_start, wipe_end],
                          ['Shift back: right hand up, base back to the pick spot', wipe_end, place_from],
                          ['Place: down, open, back off, left hand home', place_from, placed]]
    if drive_back:
        document['stages'].append(['Drive back out to the start', placed, end - 2.])
    document['stages'].append(['Hold', end - 2., end])
    document['name'] = f'pick_wipe_{pattern}_fwd{forward_m:.2f}_right{right_m:+.2f}'
    document['pick'] = dict(object_top_m=[round(float(v), 4) for v in top], lift_m=lift_m, grip_max_s=grip_max_s,
                            table_height_m=table_height_m, tilt_deg=tilt_deg)
    span = contact_span(document)
    if span > grip_max_s - GRIP_SPARE_S:
        raise ValueError(f'the object is held {span:.0f} s, over grip_max_s {grip_max_s:g} - {GRIP_SPARE_S:g} s: wipe less '
                         '(--right), creep more (--creep) or raise --grip-max-s (at most 120)')
    document['pick']['contact_s'] = round(span, 1)
    return document


def clearance_note(document):
    """Fingertip centre height above the table at the grasp; None without a table height."""
    pick = document['pick']
    if pick['table_height_m'] is None:
        return None
    above = pick['object_top_m'][2] - GRASP_DEPTH_M - pick['table_height_m']
    note = f'fingertip centre {1000 * above:.0f} mm above the table at the grasp'
    if above < .015:
        note += (': the fingertips are the gripper\'s lowest point, so this is all the clearance; table height and '
                 'arm sag errors of 5-10 mm can put them on the table')
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--object-yaml', help="scripts/detect_object_zed.py's output (grasp_point_odometry_m)")
    where.add_argument('--object', type=float, nargs=2, metavar=('X', 'Y'),
                       help='object centre from the base centre at startup: ahead, left (m, tape measure)')
    parser.add_argument('--object-height', type=float,
                        help="object top above the table, m (default: --object-yaml's object_top_m, else the bottle's 0.215)")
    parser.add_argument('--table-height', type=float, help='tabletop above the floor, m (default: the detection, else '
                        'the eraser calibration table)')
    parser.add_argument('--lift', type=float, help='lift for the run (default: from the table height and the eraser '
                        'contact calibration, as scripts/wipe_side.sh --table-height)')
    parser.add_argument('--forward', type=float, required=True)
    parser.add_argument('--right', type=float, default=-.40, help='sideways wipe, m; negative: toward the left')
    parser.add_argument('--creep', type=float, default=.025)
    parser.add_argument('--pitch', type=float, default=wipe.PITCH_DOWN_DEG)
    parser.add_argument('--pattern', default='zigzag', choices=['zigzag', 'circles'])
    parser.add_argument('--radius', type=float, default=wipe.CIRCLE_RADIUS_M)
    parser.add_argument('--circle-time', type=float, default=wipe.CIRCLE_S)
    parser.add_argument('--tilt', type=float, help=f'gripper axis from vertical, away from the robot (default '
                        f'{TALL_TILT_DEG:g} for objects over 10 cm tall, else {LOW_TILT_DEG:g})')
    parser.add_argument('--grip-max-s', type=float, default=120., help="the driver's grip mode limit (60 default, at "
                        'most 120); umi_pick.py must use the same')
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    if a.object_yaml:
        detected = yaml.safe_load(Path(a.object_yaml).read_text())
        top = detected['grasp_point_odometry_m']
        height = a.object_height or detected.get('object_top_m', BOTTLE_TOP_M)
        table = a.table_height if a.table_height is not None else top[2] - height
    else:
        table = a.table_height if a.table_height is not None else \
            yaml.safe_load(wipe.ERASER.read_text())['contact']['table_height_m']
        top = [*a.object, table + (a.object_height or BOTTLE_TOP_M)]
    lift = a.lift if a.lift is not None else wipe.lift_for_table(table)[0]
    tilt = a.tilt if a.tilt is not None else TALL_TILT_DEG if top[2] - table > .10 else LOW_TILT_DEG
    document = build(top, lift, a.forward, a.right, a.creep, a.pitch, a.pattern, a.radius, a.circle_time, tilt,
                     table_height_m=round(table, 4), grip_max_s=a.grip_max_s)
    Path(a.output).write_text(yaml.safe_dump(document, sort_keys=False))
    events = ', '.join(f'{kind} at {t:.1f} s' for t, kind in gripper_events(document))
    print(f'pick at {np.round(top, 3).tolist()} (odometry), table {table:.3f} m, lift {lift} m; wipe {abs(a.right):.2f} m '
          f'toward the left; gripper tilt {tilt:g} deg; {document["stages"][-1][2]:.0f} s in all; gripper {events}; object held '
          f'{document["pick"]["contact_s"]:.0f} s (limit {a.grip_max_s:g} - {GRIP_SPARE_S:g})')
    print(clearance_note(document) or 'no table height: fingertip clearance not checked')
    print(f'run: scripts/robot_run.sh sim|robot {a.output} --lift {lift}')


if __name__ == '__main__':
    main()
