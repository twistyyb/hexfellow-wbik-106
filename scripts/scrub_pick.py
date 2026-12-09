"""Pick an object off the line with the left hand while the right hand scrubs, and put it back after the scrub has passed.

Takes a finished scrub plan (scripts/make_trace_plan.py's document: the right hand weaving along the line, the base
sliding with it, the left hand riding with the base) and adds the left hand's job:

  1. the scrub goes toward the left; just before the pad would reach the object (it is kept --clear m of line away) the
     left hand has picked the object up (the scrub does not stop: the pick runs alongside it), and holds it up out of the way;
  2. the scrub carries on past the object's spot, until the pad is --clear m beyond it;
  3. the right hand lifts well over the object's height, the base slides back to the right until the left hand can reach
     the spot, the left hand puts the object down, goes home, and the base slides forward again, the lifted pad crossing
     over the object without touching it;
  4. the right hand lowers and the scrub resumes on the far side.

If the left hand cannot reach the object during the scrub (the base slid past it too early), the scrub stops for the
pick instead, at the last moment it can. Gripper events are tags on the left segments, read by scripts/umi_pick.py.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pick_place as place  # noqa: E402
import make_pick_wipe as pw  # noqa: E402
import make_wipe_area as W  # noqa: E402
from hexfellow_deploy.trajectory.trajectory import ramped  # noqa: E402

PICK_S = pw.APPROACH_S + pw.DESCEND_S + pw.CLOSE_S + pw.LIFT_S + pw.STOW_S          # open to stowed
PLACE_S = pw.APPROACH_S + pw.DESCEND_S + pw.RELEASE_S + pw.BACK_OFF_S + pw.HOME_S
# the left hand's good spot for an object, from Liam's robot picks (scripts/make_pick_place.py): the object this far ahead of and
# beside the left shoulder, never past MAX_AHEAD (0.71 m tracked 66 mm short in sim); a few cm of slack either way
IDEAL_AHEAD_M, IDEAL_BESIDE_M, MAX_AHEAD_M, SLACK_M = place.REACH_AHEAD_M, place.REACH_BESIDE_M, place.MAX_REACH_AHEAD_M, .05
RIGHT_CLEAR_M, RIGHT_LIFT_S = .07, 4.         # the right pad crosses this far above the object's top
TUBE_TOP_M = .09                              # the grey tube's top above the table (detect_object_zed.OBJECTS['tube']); the bottle is 0.215
THIN = 4                                      # keep every 4th path point: the runtime reads the plan file slowly
SLIDE_SPEED_M_S = .05
SETTLE_S = place.SETTLE_S
LEFT_RAMP_S = .05      # the left hand's copy of the base path keeps its speed: no slow start in the middle of the scrub


def _rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _line(by=None, to=None, seconds=1., rotate=None, **tags):
    segment = dict(type='line', duration=round(float(seconds), 4), **tags)
    if by is not None:
        segment['by'] = [round(float(v), 5) for v in by]
    else:
        segment['to'] = [round(float(v), 5) for v in to]
    if rotate is not None:
        segment['rotate'] = rotate
    return segment


def _hold(seconds, **tags):
    return dict(type='hold', duration=round(float(seconds), 4), **tags)


def _total(segments):
    return sum(s['duration'] for s in segments)


def _mirror(segment, psi, left_rel):
    """The left hand's copy of one base segment (it rides with the base): the segment and the base's yaw after it."""
    kind, d = segment['type'], segment['duration']
    angle = math.radians((segment.get('rotate') or {}).get('angle_deg', 0.))
    if kind == 'hold':
        return _hold(d), psi
    if kind == 'path':
        return dict(segment, points=[list(p) for p in segment['points']]), psi
    swing = (_rz(psi + angle) - (_rz(psi) if 'by' in segment else np.eye(2))) @ left_rel     # the hand swings round the base
    rotate = {'axis': [0, 0, 1], 'angle_deg': segment['rotate']['angle_deg']} if angle else None
    if 'by' in segment:
        by = np.array(segment['by'][:2]) + swing
        return _line(by=[by[0], by[1], 0.], seconds=d, rotate=rotate), psi + angle
    to = np.array(segment['to'][:2]) + swing
    return _line(to=[to[0], to[1], 0.], seconds=d, rotate=rotate), psi + angle


def add_pick_and_place(document, object_xy=None, at_fraction=None, lift_m=.365, table_height_m=.7303,
                       object_height_m=TUBE_TOP_M, tilt_deg=None, depth_m=place.DEPTH_M, correction_m=place.HAND_CORRECTION_M,
                       clear_m=.17, grip_max_s=120.):
    """Add the left hand's pick-up and put-down to a scrub plan, in place. The object (its top is object_height_m above the table)
    is at object_xy (forward, left, m, from where the base starts) or, with at_fraction, that far along the line. The pick runs
    alongside the scrub when the scrub passes through the left hand's good spot in time, else the scrub stops for it."""
    base, right = document['base'], document['hands']['right']
    paths = [i for i, s in enumerate(base) if s['type'] == 'path']
    if len(paths) != 1:
        raise ValueError('a pick needs exactly one wipe path in the plan')
    k = paths[0]
    tilt_deg = tilt_deg or place.TILT_DEG        # 75, as the pick-and-place that worked on the robot (not make_pick_wipe's height rule)
    hand_offset = np.array((document.get('plan') or {}).get('hand_offset') or (0., 0.))
    carry_l, carry_rotation = pw.carry_pose(lift_m)
    left_rel = carry_l[:2].copy()
    shoulder_y = left_rel[1]

    base_xy, psi = np.zeros(2), 0.
    for s in base[:k]:
        if 'by' in s:
            base_xy = base_xy + s['by'][:2]
        psi += math.radians((s.get('rotate') or {}).get('angle_deg', 0.))
    hand_xy = (carry_l * [1, -1, 1])[:2] + hand_offset + np.sum([s['by'][:2] for s in right[:k] if 'by' in s] or [[0., 0.]], axis=0)
    wipe_b, wipe_h = base[k], right[k]
    pts_b, pts_h = np.array(wipe_b['points'], float), np.array(wipe_h['points'], float)
    progress = np.array(wipe_b['progress'], float)
    n, total_s, ramp = len(pts_b), float(wipe_b['duration']), float(wipe_b.get('ramp', 1.))
    v = progress[-1] / (total_s - ramp)
    when = lambda i: float(progress[i] / v + ramp / 2)
    B, H = base_xy + pts_b[:, :2], hand_xy + pts_h[:, :2]
    R = _rz(psi)
    ahead_axis, left_axis = R @ [1., 0.], R @ [0., 1.]

    turn = max(3, int(round(2 * math.pi / .02)))
    kernel = np.ones(turn) / turn
    centre = np.c_[[np.convolve(np.pad(H[:, i], turn, mode='edge'), kernel, mode='same')[turn:-turn] for i in range(2)]].T
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    if at_fraction is not None:
        object_xy = centre[min(int(np.searchsorted(along, along[-1] * at_fraction)), n - 1)]
    object_xy = np.asarray(object_xy, float)
    i_o = int(np.argmin(np.linalg.norm(centre - object_xy, axis=1)))
    if np.linalg.norm(centre[i_o] - object_xy) > .06:
        raise ValueError(f'the object is {100 * np.linalg.norm(centre[i_o] - object_xy):.0f} cm from the line: it has to sit on it')
    i_a = int(np.searchsorted(along, along[i_o] - clear_m, side='right') - 1)
    i_b = int(min(np.searchsorted(along, along[i_o] + clear_m), n - 1))
    if i_a < 1:
        raise ValueError(f'the object is within {100 * clear_m:.0f} cm of the start of the line: no room to pick it up first')
    top = np.array([*object_xy, table_height_m + object_height_m])

    def offsets(base_at, point):
        d = point - (base_at + left_axis * shoulder_y)
        return float(d @ ahead_axis), float(d @ left_axis)

    def good(base_at):
        ahead, beside = offsets(base_at, object_xy)
        return (IDEAL_AHEAD_M - SLACK_M <= ahead <= MAX_AHEAD_M and abs(beside - IDEAL_BESIDE_M) <= SLACK_M + .02)

    base_at = lambda t: B[min(n - 1, int(np.searchsorted(progress, max(0., t - ramp / 2) * v)))]
    GRASP_TAIL, GRASP_HEAD = pw.CLOSE_S + pw.LIFT_S + pw.STOW_S, pw.APPROACH_S + pw.DESCEND_S
    t_a, inline = when(i_a), None
    for t_end in np.arange(t_a, GRASP_HEAD + GRASP_TAIL, -.5):          # the latest pick that fits in the scrub before the pad nears
        if all(good(base_at(t)) for t in np.arange(t_end - GRASP_TAIL - GRASP_HEAD, t_end - GRASP_TAIL + .01, 1.)):
            inline = float(t_end)
            break

    def ideal_base(at):
        """The base spot from which the left hand has the object where Liam's picks put it, kept off the table edge."""
        shoulder = object_xy - ahead_axis * IDEAL_AHEAD_M - left_axis * IDEAL_BESIDE_M
        target = shoulder - left_axis * shoulder_y
        target[0] = min(target[0], max(float(np.max(B[:, 0])), at[0]))        # no nearer the edge than the scrub itself goes
        if offsets(target, object_xy)[0] > MAX_AHEAD_M:
            raise ValueError('the object is too far in for the left hand with the base this close to the table: move it nearer the edge')
        return target

    def grasp(base_g):
        home, grasp_r, rotate, unrotate, pad = pw.grasp_plan(top - [0., base_g[1], 0.], lift_m, base_g[0], tilt_deg, depth_m, table_height_m)
        side = np.array([0., base_g[1], 0.])
        return home + side, grasp_r, rotate, unrotate, pad + side + [correction_m[0], 0., correction_m[1]]

    rel = lambda world: np.asarray(world, float) - carry_l

    def pick_steps(base_g, settle=0.):
        home, g, rotate, _, pad = grasp(base_g)
        return ([_hold(settle)] if settle else []) + [
            _line(to=rel(pad - pw.HOVER_M * g[:, 2]), seconds=pw.APPROACH_S, rotate=rotate, gripper='open'),
            _line(to=rel(pad), seconds=pw.DESCEND_S), _hold(pw.CLOSE_S, gripper='close'),
            _line(by=[0., 0., pw.LIFT_M], seconds=pw.LIFT_S), _line(by=[pw.STOW_OUT_M, 0., 0.], seconds=pw.STOW_S)]

    def place_steps(base_g):
        home, _, _, unrotate, pad = grasp(base_g)
        spot = pad + [0., 0., pw.PLACE_ABOVE_M]
        return [_line(to=rel(spot + [0., 0., pw.PLACE_HOVER_M]), seconds=pw.APPROACH_S), _line(to=rel(spot), seconds=pw.DESCEND_S),
                _hold(pw.RELEASE_S, gripper='open'), _line(by=[0., 0., pw.BACK_OFF_M], seconds=pw.BACK_OFF_S),
                _line(to=rel(home), seconds=pw.HOME_S, rotate=unrotate)]

    def ride(i0, i1, seconds, ramp_s=LEFT_RAMP_S):
        idx = sorted(set(range(i0, i1 + 1, THIN)) | {i1})
        prog = progress[idx] - progress[i0]
        sub = pts_b[idx] - pts_b[i0]
        return dict(type='path', points=[[round(float(a), 6), round(float(b), 6), 0.] for a, b, _ in sub],
                    progress=[round(float(p), 8) for p in prog], duration=round(seconds, 4), ramp=ramp_s)

    def piece(i0, i1):
        idx = sorted(set(range(i0, i1 + 1, THIN)) | {i1})
        prog = progress[idx] - progress[i0]
        sec = float(prog[-1] / v + ramp)
        mk = lambda pts: dict(type='path', points=[[round(float(a), 6), round(float(b), 6), round(float(c), 6)] for a, b, c in pts[idx] - pts[i0]],
                              progress=[round(float(p), 8) for p in prog], duration=round(sec, 4), ramp=ramp)
        return mk(pts_h), mk(pts_b), sec

    lift_h = object_height_m + RIGHT_CLEAR_M

    def excursion(i, target, left_steps):
        """Right pad up over the object, base to target, the left hand's steps, base back to the line, pad down."""
        slide = target - B[i]
        s3 = [round(float(x), 5) for x in (slide[0], slide[1], 0.)]
        back = [-x for x in s3]
        slide_s = max(6., float(np.linalg.norm(slide)) / SLIDE_SPEED_M_S)
        dwell = _total(left_steps)
        r = [_line(by=[0., 0., lift_h], seconds=RIGHT_LIFT_S), _line(by=s3, seconds=slide_s), _hold(dwell),
             _line(by=back, seconds=slide_s), _line(by=[0., 0., -lift_h], seconds=RIGHT_LIFT_S)]
        b = [_hold(RIGHT_LIFT_S), _line(by=s3, seconds=slide_s), _hold(dwell), _line(by=back, seconds=slide_s), _hold(RIGHT_LIFT_S)]
        l = [_hold(RIGHT_LIFT_S), _line(by=s3, seconds=slide_s)] + left_steps + [_line(by=back, seconds=slide_s), _hold(RIGHT_LIFT_S)]
        return r, b, l, RIGHT_LIFT_S * 2 + slide_s * 2 + dwell, float(np.linalg.norm(slide))

    left, p = [], 0.
    for s in base[:k]:
        seg, p = _mirror(s, p, left_rel)
        left.append(seg)
    new_right, new_base = list(right[:k]), list(base[:k])
    wipe_from = _total(base[:k])
    labels, slides = [], []

    def extend(r, b, l, sec, name):
        new_right.extend(r if isinstance(r, list) else [r])
        new_base.extend(b if isinstance(b, list) else [b])
        left.extend(l if isinstance(l, list) else [l])
        labels.append((name, sec))

    if inline is not None:
        a1, b1, sec1 = piece(0, i_b)
        t_pe, t_ps = inline, inline - GRASP_TAIL - GRASP_HEAD
        i_ps, i_pe = (int(np.searchsorted(progress, max(0., t - ramp / 2) * v)) for t in (t_ps, t_pe))
        l = ([ride(0, max(i_ps, 1), t_ps)] if t_ps > .05 else []) + pick_steps(base_at(t_ps + GRASP_HEAD)) + [ride(min(i_pe, i_b - 1), i_b, sec1 - t_pe)]
        extend(a1, b1, l, sec1, 'Wipe: follow the line, the left hand picks the object up')
    else:
        a1, b1, sec1 = piece(0, i_a)
        extend(a1, b1, ride(0, i_a, sec1), sec1, 'Wipe: follow the line up to the object')
        target = ideal_base(B[i_a])
        r, b, l, sec, slide = excursion(i_a, target, pick_steps(target, SETTLE_S))
        extend(r, b, l, sec, 'Lift the pad, slide to the object, pick it up with the left hand, slide back')
        slides.append(slide)
        a2, b2, sec2 = piece(i_a, i_b)
        extend(a2, b2, ride(i_a, i_b, sec2), sec2, 'Wipe: carry on past the object')
    target = ideal_base(B[i_b])
    r, b, l, sec, slide = excursion(i_b, target, place_steps(target))
    extend(r, b, l, sec, 'Past the object: slide back, put it down, lift the pad over it')
    slides.append(slide)
    if i_b < n - 1:
        a3, b3, sec3 = piece(i_b, n - 1)
        extend(a3, b3, ride(i_b, n - 1, sec3), sec3, 'Wipe: scrub the far side')
    for s in base[k + 1:]:
        seg, p = _mirror(s, p, left_rel)
        left.append(seg)
    new_right += right[k + 1:]
    new_base += base[k + 1:]
    shift = sum(sec for _, sec in labels) - total_s

    document['base'], document['hands'] = new_base, dict(right=new_right, left=left)
    document['options'] = dict(document['options'], idle_arm='trajectory')
    old = document['stages']
    wipe_stage = next(i for i, s in enumerate(old) if s[0].startswith('Wipe'))
    stages, c = [], wipe_from
    for i, (label, a, b) in enumerate(old):
        if i == wipe_stage:
            for name, sec in labels:
                stages.append([name, round(c, 2), round(c + sec, 2)])
                c += sec
        else:
            d = shift if i > wipe_stage else 0.
            stages.append([label, round(a + d, 2), round(b + d, 2)])
    document['stages'] = stages
    end = max(_total(new_right), _total(new_base), _total(left))
    for hand in (new_right, new_base, left):
        if end - _total(hand) > 1e-6:
            hand.append(_hold(end - _total(hand)))
    document['name'] = document.get('name', 'trace_line') + '_pick'
    document['pick'] = dict(object_top_m=[round(float(x), 4) for x in top], lift_m=lift_m, grip_max_s=grip_max_s,
                            table_height_m=round(float(table_height_m), 4), tilt_deg=tilt_deg,
                            drive_xy_m=[0., 0.])
    span = pw.contact_span(document)
    if span > grip_max_s - pw.GRIP_SPARE_S:
        raise ValueError(f'the object would be held {span:.0f} s, over {grip_max_s:g} - {pw.GRIP_SPARE_S:g} s')
    document['pick']['contact_s'] = round(span, 1)
    document.setdefault('plan', {}).update(pick_object_xy=[round(float(x), 4) for x in object_xy], pick_inline=inline is not None,
                                           slides_m=[round(x, 3) for x in slides])
    return dict(object_xy=object_xy, inline=inline is not None, slides_m=slides, held_s=span, total_s=end, extra_s=shift)
