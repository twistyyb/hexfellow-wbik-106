"""Planner for scripts/trace_line.sh's two-phase run that also moves an object out of the eraser's way: the second plan
(scripts/make_trace_plan.py) gets a left-hand pick before the eraser reaches the object and a place after it has passed.

  .venv/bin/python scripts/umi_pick.py --close-to-deg 12 --speed-cap-pct 4.5      # first, in its own terminal
  CLOSE_STANDOFF=0.38 VERIFY=1 TRACK_TABLE=1 PLAN_SCRIPT=scripts/plan_trace_pick.py PLAN_ARGS="--shape circle" \\
      scripts/robot_run.sh robot sense --lift 0.365

(trace_line.sh sets these itself but always picks scripts/make_trace_plan.py.) The approach plan passes through
unchanged. For the scrub plan the object is found with the head camera against the table sensed from up close
(--object X Y skips the camera), make_trace_plan.py plans the line, and wrap() splices into it:
  pick   the last moment before the eraser comes near the object at which the left hand reaches it and the eraser is
         at least SEPARATION_M from it: the eraser and base hold while the left gripper comes over the object
         (make_pick_place's tilt, depth and hand correction), closes and lifts it; the left hand then rides the base
  place  once the eraser has passed for good: the eraser lifts, base and eraser slide back to the pick position, the
         left hand puts the object back where it stood, opens and returns to its carry pose; base and eraser slide
         forward again, the eraser lowers and the line goes on
If the eraser never comes near the object, the plan is left as it is (the gripper stays open). Refuses if the left
hand can't reach the object, or the hold (close to open) is over grip_max_s - GRIP_SPARE_S.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pick_place as place  # noqa: E402
import make_pick_wipe as pw  # noqa: E402
from plan_pick_place import TABLE_HEIGHT_M, WIDE_GREY_HSV  # noqa: E402
from hexfellow_deploy.trajectory.trajectory import ramped  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBJECT_HEIGHT_M = .09
OBJECT_RADIUS_M = .04
PAD_HALF_DIAGONAL_M = .065      # eraser pad 0.115 x 0.06
SEPARATION_M = .45              # eraser from the object at the pick: plan_pick_wipe's 0.46 kept the arms 0.41 m apart
STOW_LEFT_M = .08               # the held object moves this far left after the lift (sim: arms 0.36 m apart without)
OVER_OBJECT_M = .035            # the eraser, sliding back over the object, clears its top by this (sim: 1.3 cm short at 14 cm up)
CANDIDATE_EVERY = 10            # path points between candidate pick and place moments


def _yaw(rotate):
    return math.radians(rotate['angle_deg']) * np.sign(rotate['axis'][2]) if rotate and abs(rotate['axis'][2]) > .5 else 0.


def _turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _ramp_times(segment):
    """Trajectory time of each point of a path segment, from its start."""
    progress = np.asarray(segment['progress'], float)
    grid = np.linspace(0., segment['duration'], int(segment['duration'] * 50) + 2)
    s = np.array([ramped(t, segment['duration'], segment.get('ramp', 1.))[0] for t in grid]) * progress[-1]
    return np.interp(progress, s, grid)


def _split_path(segment, k):
    """Two path segments at point k, at the same speed (each gets its own ramps)."""
    points, progress = np.asarray(segment['points'], float), np.asarray(segment['progress'], float)
    ramp = segment.get('ramp', 1.)
    speed = progress[-1] / (segment['duration'] - ramp)
    first = dict(segment, points=points[:k + 1].round(7).tolist(), progress=progress[:k + 1].round(7).tolist(),
                 duration=round(float(progress[k] / speed + ramp), 3))
    second = dict(segment, points=(points[k:] - points[k]).round(7).tolist(),
                  progress=(progress[k:] - progress[k]).round(7).tolist(),
                  duration=round(float((progress[-1] - progress[k]) / speed + ramp), 3))
    return [first, second]


def moments(document, right_start):
    """Every segment boundary and every CANDIDATE_EVERY-th path point: (time, segment index, point index or None,
    eraser xy, base x y yaw, on a path). Positions in the plan frame (the base at the plan start)."""
    out, t, hand, base = [], 0., np.array(right_start[:2], float), np.zeros(3)
    for i, (h, b) in enumerate(zip(document['hands']['right'], document['base'])):
        out.append((t, i, None, hand.copy(), base.copy(), False))
        if h['type'] == 'path':
            times = _ramp_times(h)
            hp, bp = np.asarray(h['points'], float)[:, :2], np.asarray(b['points'], float)[:, :2]
            out += [(t + times[k], i, k, hand + hp[k], base + [*bp[k], 0.], True) for k in range(1, len(hp) - 1)]
            hand, base = hand + hp[-1], base + [*bp[-1], 0.]
        elif h['type'] == 'line':
            hand = right_start[:2] + h['to'][:2] if 'to' in h else hand + h['by'][:2]
            xy = np.asarray(b['to'][:2], float) if 'to' in b else base[:2] + b['by'][:2]
            base = np.r_[xy, base[2] + _yaw(b.get('rotate'))]
        t += h['duration']
    return out


def ride(base_segments, left_offset_xy):
    """Left segments that keep the left hand fixed relative to the base."""
    out, xy, yaw = [], np.zeros(2), 0.
    for b in base_segments:
        if b['type'] == 'line':
            new_xy = np.asarray(b['to'][:2], float) if 'to' in b else xy + b['by'][:2]
            new_yaw = yaw + _yaw(b.get('rotate'))
            by = new_xy - xy + (_turn(new_yaw) - _turn(yaw)) @ left_offset_xy
            segment = dict(type='line', by=[round(float(by[0]), 5), round(float(by[1]), 5), 0.], duration=b['duration'])
            if b.get('rotate'):
                segment['rotate'] = b['rotate']
            out.append(segment)
            xy, yaw = new_xy, new_yaw
        else:
            out.append(dict(b))
            if b['type'] == 'path':
                xy = xy + b['points'][-1][:2]
    return out


def wrap(document, object_top, lift_m, table_height_m, grip_max_s=120., separation_m=SEPARATION_M):
    """The trace plan with the left-hand pick and place spliced in, or None when the eraser never comes near the object."""
    top = np.asarray(object_top, float)
    left_start, _ = pw.carry_pose(lift_m)
    right_start = left_start * [1, -1, 1]
    every = moments(document, right_start)
    near = PAD_HALF_DIAGONAL_M + OBJECT_RADIUS_M
    on_path = [m for m in every if m[5]]
    distance = [np.linalg.norm(m[3] - top[:2]) for m in on_path]
    if not on_path or min(distance) > near:
        return None
    first_near = next(m[0] for m, d in zip(on_path, distance) if d <= near)
    last_near = max(m[0] for m, d in zip(on_path, distance) if d <= near)
    candidates = [m for m in every if m[2] is None or m[2] % CANDIDATE_EVERY == 0]

    why = 'the eraser starts too close to it'
    for t, i, k, hand, base, _ in sorted((m for m in candidates if m[0] <= first_near), key=lambda m: -m[0]):
        if np.linalg.norm(hand - top[:2]) < separation_m:
            continue
        if abs(math.degrees(base[2])) > place.MAX_YAW_DEG:
            why = f'the base is turned {math.degrees(base[2]):.0f} deg'
            continue
        if top[0] - base[0] > place.MAX_REACH_AHEAD_M:
            why = f'it is {top[0] - base[0] - place.MAX_REACH_AHEAD_M + .005:.2f} m too far ahead of the left shoulder'
            continue
        side = np.array([0., base[1], 0.])
        try:
            _, grasp, rotate, unrotate, pad = pw.grasp_plan(top - side, lift_m, base[0], place.TILT_DEG, place.DEPTH_M,
                                                            table_height_m)
        except ValueError as error:
            why = str(error)
            continue
        pick_at = (t, i, k, base)
        break
    else:
        raise ValueError(f'no moment before the eraser reaches the object where the left hand can pick it: {why}')
    pad = pad + side + [place.HAND_CORRECTION_M[0], 0., place.HAND_CORRECTION_M[1]]
    home = np.r_[base[:2] + _turn(base[2]) @ left_start[:2], left_start[2]] - left_start
    later = [m for m in candidates if m[0] > last_near]
    if not later:
        raise ValueError('the eraser is still near the object when the line ends')
    t_place, j, kj, hand_place, base_place, _ = later[0]
    back = np.r_[pick_at[3][:2] - base_place[:2], 0.]
    if np.linalg.norm(hand_place + back[:2] - top[:2]) < separation_m - .05:
        raise ValueError('the eraser, slid back with the base, would be too close to the object for the place')

    shift_s = round(float(max(6., np.linalg.norm(back) / pw.SHIFT_SPEED_M_S)), 1)
    pick_s = pw.APPROACH_S + pw.DESCEND_S + pw.CLOSE_S + pw.LIFT_S + pw.STOW_S
    place_s = pw.APPROACH_S + pw.DESCEND_S + pw.RELEASE_S + pw.BACK_OFF_S + pw.HOME_S
    by = lambda v, s: dict(type='line', by=[round(float(x), 5) for x in v], duration=s)
    labels, t = [], 0.
    for h in document['hands']['right']:
        labels.append(next((l for l, a, b in document['stages'] if a - 1e-6 <= t < b - 1e-6), document['stages'][-1][0]))
        t += h['duration']
    right = [dict(h, stage=l) for h, l in zip(document['hands']['right'], labels)]
    base_path = [dict(b) for b in document['base']]
    picking, placing = 'Pick: left gripper over the object, down, close, lift', \
        'Place: eraser up, slide back, put the object back' + (', slide forward' if kj is not None else '') + ', eraser down'
    for index, point, label in sorted([(j, kj, 'place'), (pick_at[1], pick_at[2], 'pick')],
                                       key=lambda m: (m[0], -1 if m[1] is None else m[1]), reverse=True):
        if point is not None:
            right[index:index + 1] = _split_path(right[index], point)
            base_path[index:index + 1] = _split_path(base_path[index], point)
            index += 1
        if label == 'pick':
            right.insert(index, dict(pw._hold(pick_s), stage=picking))
            base_path.insert(index, dict(pw._hold(pick_s), marker='pick'))
        else:
            up = float(max(pw.RIGHT_LIFT_M, top[2] - table_height_m + OVER_OBJECT_M))
            up_s = round(pw.RIGHT_LIFT_S * up / pw.RIGHT_LIFT_M, 1)
            again = [by(-back, shift_s), by([0., 0., -up], up_s)] if point is not None else \
                [by([0., 0., -(up - .01)], up_s)]       # the line is over: down near the table, far from the object
            right[index:index] = [dict(s, stage=placing) for s in (
                by([0., 0., up], up_s), by(back, shift_s), pw._hold(place_s), *again)]
            base_path[index:index] = [pw._hold(up_s), by(back, shift_s), dict(pw._hold(place_s), marker='place'),
                                      *[dict(s, by=[0., 0., 0.]) if s['by'][2] else s for s in again]]
    left = []
    for segment in ride(base_path, left_start[:2]):
        kind = segment.pop('marker', None)
        if kind == 'pick':
            left += [pw._to(pad - pw.HOVER_M * grasp[:, 2] - left_start, pw.APPROACH_S, rotate, gripper='open'),
                     pw._to(pad - left_start, pw.DESCEND_S),
                     pw._hold(pw.CLOSE_S, gripper='close'),
                     by([0., 0., pw.LIFT_M], pw.LIFT_S),
                     by([0., STOW_LEFT_M, 0.], pw.STOW_S)]
        elif kind == 'place':
            down = pad + [0., 0., pw.PLACE_ABOVE_M] - left_start
            left += [pw._to(down + [0., 0., pw.PLACE_HOVER_M], pw.APPROACH_S),
                     pw._to(down, pw.DESCEND_S),
                     pw._hold(pw.RELEASE_S, gripper='open'),
                     by([0., 0., pw.BACK_OFF_M], pw.BACK_OFF_S),
                     pw._to(home, pw.HOME_S, unrotate)]
        else:
            left.append(segment)
    for segment in base_path:
        segment.pop('marker', None)

    stages, t, held = [], 0., False
    for segment in right:
        label = segment.pop('stage')
        held = (held or label == picking) and label != placing
        if held and label.startswith('Wipe'):
            label += ', holding the object'
        if stages and stages[-1][0] == label:
            stages[-1][2] = round(t + segment['duration'], 2)
        else:
            stages.append([label, round(t, 2), round(t + segment['duration'], 2)])
        t += segment['duration']

    out = dict(document, name=document['name'].replace('trace_line', 'trace_pick'), hands=dict(right=right, left=left),
               base=base_path, stages=stages)
    out['options'] = dict(document['options'], idle_arm='trajectory')
    out['pick'] = dict(object_top_m=[round(float(v), 4) for v in top], lift_m=lift_m, grip_max_s=grip_max_s,
                       table_height_m=table_height_m, tilt_deg=place.TILT_DEG, depth_m=place.DEPTH_M,
                       correction_m=list(place.HAND_CORRECTION_M), eraser_closest_m=round(float(min(distance)), 4))
    span = pw.contact_span(out)
    if span > grip_max_s - pw.GRIP_SPARE_S:
        raise ValueError(f'the object would be held {span:.0f} s, over grip_max_s {grip_max_s:g} - {pw.GRIP_SPARE_S:g} s: '
                         'a shorter line past the object, or a faster scrub (--advance 0.05)')
    out['pick']['contact_s'] = round(span, 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lift', type=float, required=True)
    parser.add_argument('--table-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--object', type=float, nargs=2, metavar=('X', 'Y'),
                        help='skip the camera: object centre in the frame of the table file')
    parser.add_argument('--table-height', type=float, default=TABLE_HEIGHT_M)
    parser.add_argument('--grip-max-s', type=float, default=120.)
    a, rest = parser.parse_known_args()
    trace = [sys.executable, 'scripts/make_trace_plan.py', '--lift', f'{a.lift:.4f}', *rest, '--table-file', str(a.table_file)]
    if '--approach-only' in rest:
        return subprocess.run([*trace, '--output', str(a.output)], cwd=ROOT).returncode
    if a.object:
        top = [*a.object, a.table_height + OBJECT_HEIGHT_M]
    else:
        detected = a.table_file.with_name('detected_object.yaml')
        if subprocess.run([sys.executable, 'scripts/detect_object_zed.py', '--table', str(a.table_file),
                           '--lift-m', f'{a.lift:.4f}', '--surface-height-m', f'{a.table_height}',
                           '--hsv', *WIDE_GREY_HSV, '--out', str(detected)], cwd=ROOT).returncode:
            return 1
        top = yaml.safe_load(detected.read_text())['grasp_point_odometry_m']
    unwrapped = a.output.with_name('trace_unwrapped.yaml')
    if subprocess.run([*trace, '--output', str(unwrapped)], cwd=ROOT).returncode:
        return 1
    document = yaml.safe_load(unwrapped.read_text())
    try:
        wrapped = wrap(document, top, a.lift, a.table_height, a.grip_max_s)
    except ValueError as error:
        raise SystemExit(f'no pick: {error}')
    if wrapped is None:
        print(f'the eraser never comes within {100 * (PAD_HALF_DIAGONAL_M + OBJECT_RADIUS_M):.0f} cm of the object at '
              f'{np.round(top, 3).tolist()}: plain trace, no pick', flush=True)
        wrapped = document
    else:
        events = ', '.join(f'{kind} at {t:.1f} s' for t, kind in pw.gripper_events(wrapped))
        print(f'trace with pick: object at {np.round(top, 3).tolist()}; gripper {events}; held '
              f'{wrapped["pick"]["contact_s"]:.0f} s of {a.grip_max_s - pw.GRIP_SPARE_S:.0f}; eraser passes '
              f'{100 * wrapped["pick"]["eraser_closest_m"]:.1f} cm from it; {wrapped["stages"][-1][2]:.0f} s in all', flush=True)
    a.output.write_text(yaml.safe_dump(wrapped, sort_keys=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
