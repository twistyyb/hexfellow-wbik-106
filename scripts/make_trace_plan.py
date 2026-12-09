"""Follow a drawn line with small strokes: find the squiggle on the sheet from the head camera and wipe along it.

    scripts/trace_line.sh robot [--shape v|circle|line] [--amplitude 0.015] [--period 0.03]

The run senses the table (scripts/sense_table_zed.py keeps the frame and tag detections), the tags register the frame on
the sheet, the longest mark becomes a centre line, and the hand weaves along it: V strokes (a triangle wave across the
line), small circles, or a plain line. Only the part of the line the hand can reach (scripts/reach.py: the chassis may not
pass the table's leg or go far under the table) is followed; the rest is reported and left alone. The base follows the
line's smooth centre; the arm covers the weave. There is no full-area fallback: with no mark in reach, no plan.

Without a camera (simulation): --squiggle-file points.json, a list of [u, v] in metres on the sheet (u right, v inward from
the area corner).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_wipe_area as W  # noqa: E402
import reach  # noqa: E402
from make_wipe_side import ERASER, TEMPLATE  # noqa: E402

SPEED_M_S = .08                # along the weaving path (slower if the turns would need more than ACCEL_M_S2)
ACCEL_M_S2 = .40               # hand acceleration allowed at the turns of the weave (the wipe circles at 4.5 s per turn need 0.16)
STEP_M = .002


def resample(points, step=STEP_M):
    pts = np.asarray(points, float)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, arc[-1], step)
    return np.c_[np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])]


def contained(points, info, margin_m=0.):
    """Which points are inside the writable area (and, with margin_m, have a circle of that radius around them inside too)."""
    inside = reach.contains(info, points)
    for angle in np.linspace(0, 2 * math.pi, 12, endpoint=False) if margin_m else ():
        inside &= reach.contains(info, points + margin_m * np.array([math.cos(angle), math.sin(angle)]))
    return inside


def extend_ends(line, length_m, info, margin_m=0., max_span_m=None, look_m=.04):
    """The line carried straight on past each end, so the circles scrub the ends instead of circling round them.

    The direction at an end is the line's slope over its last look_m (the spatial derivative, averaged against noise).
    Each extension stops where it would leave the writable area, and both shrink together if the base could not slide
    far enough to follow them (max_span_m of sideways travel)."""
    pts = np.asarray(line, float)
    if length_m <= 0 or len(pts) < 3:
        return pts

    def carry_on(end_first):
        p = pts[::-1] if end_first else pts
        along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        far = np.flatnonzero(along[-1] - along >= look_m)         # points at least look_m back from this end
        direction = p[-1] - p[far[-1] if len(far) else 0]
        norm = np.linalg.norm(direction)
        return None if norm < 1e-9 else direction / norm

    ends = [(carry_on(False), pts[-1]), (carry_on(True), pts[0])]
    for scale in (1., .8, .6, .4, .2, 0.):
        made = []
        for direction, origin in ends:
            if direction is None or scale == 0.:
                made.append(np.zeros((0, 2)))
                continue
            steps = np.arange(STEP_M, length_m * scale + 1e-9, STEP_M)
            ext = origin + steps[:, None] * direction
            ok = contained(ext, info, margin_m)
            made.append(ext[:int(np.argmin(ok)) if not ok.all() else len(ext)])
        whole = np.vstack([made[1][::-1], pts, made[0]])
        if max_span_m is None or np.ptp(whole[:, 0]) <= max_span_m:
            return whole
    return pts


def longest_inside(points, info, margin_m=0.):
    """(the longest run of points inside the writable area, metres of line left out). With margin_m, a point counts only
    when a circle of that radius around it is inside too (the hand circles about the line)."""
    inside = contained(points, info, margin_m)
    best, start = (0, 0), None
    for i, ok in enumerate(np.r_[inside, False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            best = max(best, (i - start, start))
            start = None
    count, first = best
    total = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    kept = float(np.sum(np.linalg.norm(np.diff(points[first:first + count], axis=0), axis=1))) if count > 1 else 0.
    return points[first:first + count], total - kept


def longest_within_span(points, span_m):
    """The longest stretch of the line whose sideways extent (u) is at most span_m: the base can only slide so far."""
    from collections import deque
    u, low, high, best, start = points[:, 0], deque(), deque(), (0, 0), 0
    for i in range(len(u)):
        while low and u[low[-1]] >= u[i]:
            low.pop()
        low.append(i)
        while high and u[high[-1]] <= u[i]:
            high.pop()
        high.append(i)
        while u[high[0]] - u[low[0]] > span_m:
            start += 1
            while low[0] < start:
                low.popleft()
            while high[0] < start:
                high.popleft()
        best = max(best, (i - start + 1, start))
    return points[best[1]:best[1] + best[0]]


def weave(centre, shape, amplitude_m, period_m):
    """The hand's path along a centre line: points at STEP_M along it, offset across (V) or around (circle) it."""
    s = np.arange(len(centre)) * STEP_M
    tangent = np.gradient(centre, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    theta = 2 * math.pi * s / period_m
    if shape == 'v':
        offset = (amplitude_m * 2 / math.pi * np.arcsin(np.sin(theta)))[:, None] * normal
    elif shape == 'circle':
        along = min(amplitude_m, .6 * period_m / (2 * math.pi))      # never back up along the line: circles stay smooth
        offset = (amplitude_m * np.sin(theta))[:, None] * normal + (along * (np.cos(theta) - 1))[:, None] * tangent
    elif shape == 'line':
        return centre.copy()
    else:
        raise ValueError(f"--shape must be v, circle or line, not {shape!r}")
    path = centre + offset
    sigma = max(1., .25 * period_m / STEP_M)               # round the corners of the V
    radius = int(3 * sigma)
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(path, ((radius, radius), (0, 0)), mode='reflect', reflect_type='odd')
    smooth = np.c_[np.convolve(padded[:, 0], kernel, 'valid'), np.convolve(padded[:, 1], kernel, 'valid')]
    smooth[0], smooth[-1] = path[0], path[-1]
    return smooth


def circle_weave(centre, radius_m, advance_m, step_rad=.02):
    """Circles of radius_m whose centre slides along the line, advance_m of line per turn.
    Returns (hand points, distance along the line of each point's centre)."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    turns = arc[-1] / advance_m
    theta = np.arange(0., 2 * math.pi * turns, step_rad)
    s = np.minimum(theta / (2 * math.pi) * advance_m, arc[-1])
    c = np.c_[np.interp(s, arc, centre[:, 0]), np.interp(s, arc, centre[:, 1])]
    return c + radius_m * np.c_[np.cos(theta), np.sin(theta)], s, turns


def base_centre(centre, u_max, v_max, arm_reach_m):
    """The smooth line the base follows: the centre line, low-passed as hard as the arm's reach allows, with the
    hand-point kept inside what the chassis allows. Returns the nominal hand points (one per centre point)."""
    last = None
    for window in (.50, .30, .20, .10, .05, 0.):
        if window == 0:
            smooth = centre.copy()
        else:
            sigma = window / 2 / STEP_M
            radius = int(3 * sigma)
            kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
            kernel /= kernel.sum()
            padded = np.pad(centre, ((radius, radius), (0, 0)), mode='reflect', reflect_type='odd')
            smooth = np.c_[np.convolve(padded[:, 0], kernel, 'valid'), np.convolve(padded[:, 1], kernel, 'valid')]
        smooth = np.c_[np.minimum(smooth[:, 0], u_max), np.minimum(smooth[:, 1], v_max)]
        last = smooth
        if np.max(np.linalg.norm(centre - smooth, axis=1)) <= arm_reach_m - .005:
            return smooth
    return last


def build_trace(centre_uv, view, gap_m, corner_right_m, yaw_rad, leg_u_m=None, shape='v', amplitude_m=.025,
                period_m=.02, speed_m_s=SPEED_M_S, accel_m_s2=ACCEL_M_S2, pitch_deg=W.PITCH_DOWN_DEG, drop_m=W.DROP_M, max_under_m=.11,
                max_sideways_m=.50, radius_m=.0512, advance_m=.022, circle_s=3.6, home=(0., 0., 0.), hand_offset=(0., 0.), arms_up=False):
    """A plan document following centre_uv (an ordered [u, v] polyline already inside the writable area).
    hand_offset: the hand starts this far (x forward, y left, in the base frame) from the carry pose, e.g. held back so the
    camera sees the sheet."""
    centre = resample(centre_uv)
    if len(centre) < 10:
        raise ValueError('The line is shorter than 2 cm: nothing to follow')
    if shape == 'circle':
        hand, along, turns = circle_weave(centre, radius_m, advance_m)
    else:
        hand = weave(centre, shape, amplitude_m, period_m)
        along, turns = np.arange(len(centre)) * STEP_M, None
    hand_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(hand, axis=0), axis=1))]
    u_max, v_max = reach.hand_limits(leg_u_m, max_under_m)
    line_base = base_centre(centre, u_max, v_max, max(.015, reach.ARM_REACH_M - (radius_m if shape == 'circle' else 0.)))
    along_line = np.arange(len(centre)) * STEP_M
    nominal = np.c_[np.interp(along, along_line, line_base[:, 0]), np.interp(along, along_line, line_base[:, 1])]
    base = nominal - [reach.HAND_RIGHT_M, reach.GRASP_AHEAD_M]
    if np.ptp(base[:, 0]) > max_sideways_m + 1e-9:
        raise ValueError(f'The base needs {100 * np.ptp(base[:, 0]):.0f} cm of sideways travel to follow this line; the limit is '
                         f'{100 * max_sideways_m:.0f} cm')
    start_u = -corner_right_m
    forward, left = (lambda gap: gap_m - gap), (lambda u: -(u - start_u))
    B0, P0 = base[0], hand[0]
    gap0 = -(B0[1] + W.FRONT_M)
    pre = max(W.PRE_GAP_M, gap0)
    if not arms_up and gap_m - W.CHASSIS_HALF_WIDTH_M * abs(math.sin(yaw_rad)) < .30 - 1e-9:
        raise ValueError('The base front must start at least 0.30 m from the table: move back, or give --gap')
    from scipy.interpolate import CubicSpline    # the curve the runtime will follow, so its real turns set the speed
    curve = CubicSpline(hand_arc, hand, bc_type='natural')
    bend = float(np.max(np.linalg.norm(curve(np.linspace(0, hand_arc[-1], 4000), 2), axis=1)))     # peak curvature, 1/m
    if shape == 'circle':
        circle_s = max(circle_s, 2 * math.pi * math.sqrt(radius_m / accel_m_s2))      # the turn's centripetal acceleration
        duration = round(float(max(8., turns * circle_s)), 2)
        speed_m_s = float(hand_arc[-1] / duration)
    else:
        speed_m_s = min(speed_m_s, math.sqrt(accel_m_s2 / bend)) if bend > 1e-6 else speed_m_s
        duration = round(float(max(8., hand_arc[-1] / speed_m_s)), 2)
    progress = np.round(hand_arc / hand_arc[-1], 7)
    axes = lambda pts, origin: [[round(float(dv), 7), round(float(-du), 7), 0.0] for du, dv in np.asarray(pts) - origin]

    moves, stages, t = [], [], 0.

    def add(label, *new):
        nonlocal t
        length = sum(h['duration'] for h, _ in new)
        moves.extend(new)
        if stages and stages[-1][0] == label:
            stages[-1][2] = round(t + length, 2)
        else:
            stages.append([label, round(t, 2), round(t + length, 2)])
        t += length

    position = np.array([forward(pre), left(B0[0])])
    arm_x = (P0[1] - B0[1]) - W.CARRY_POSE[0]
    extra_right = (P0[0] - B0[0]) - reach.HAND_RIGHT_M
    shift = W.turn_z(yaw_rad, position)
    carried = W.turn_z(yaw_rad, W.CARRY_POSE) - W.CARRY_POSE + W.turn_z(yaw_rad, (arm_x, -extra_right)) - np.asarray(hand_offset, float)
    rotation = Rotation.from_euler('z', yaw_rad) * Rotation.from_euler('y', pitch_deg, degrees=True)
    vector = rotation.as_rotvec()
    approach_s = round(float(max(8., np.linalg.norm(position) / W.APPROACH_M_S, abs(math.degrees(yaw_rad)) / 4.)), 2)
    hand_move = {'type': 'line', 'by': [round(float(shift[0] + carried[0]), 5), round(float(shift[1] + carried[1]), 5),
                                        round(-(drop_m - W.HOVER_M), 5)],
                 'rotate': {'axis': [round(float(v), 6) for v in vector / np.linalg.norm(vector)],
                            'angle_deg': round(float(np.degrees(np.linalg.norm(vector))), 4)},
                 'duration': approach_s}
    body_move = {'type': 'line', 'by': [round(float(shift[0]), 5), round(float(shift[1]), 5), 0.0], 'duration': approach_s}
    if abs(yaw_rad) > 1e-6:
        body_move['rotate'] = {'axis': [0, 0, 1], 'angle_deg': round(math.degrees(yaw_rad), 4)}
    add('Approach: drive to face the table, turn wrist', W.hold(1.), (hand_move, body_move))
    first = len(moves)
    into = forward(gap0) - position[0]
    add(f'Go straight in to {100 * -gap0:.0f} cm under the edge' if gap0 < 0 else 'Go straight in',
        W.line((into, 0.), duration=max(3., abs(into) / W.APPROACH_M_S)), W.hold(2.),
        W.line((0., 0.), (0., 0., -W.HOVER_M), 2.5), W.hold(.5))
    add(f'Wipe: follow the line with {"V strokes" if shape == "v" else shape + "s"}',
        ({'type': 'path', 'points': axes(hand, P0), 'progress': progress.tolist(), 'duration': duration, 'ramp': 1.5},
         {'type': 'path', 'points': axes(base, B0), 'progress': progress.tolist(), 'duration': duration, 'ramp': 1.5}))
    back = -(base[-1][1] + W.FRONT_M) - W.EXIT_GAP_M
    add('Lift off and back away', W.hold(1.), W.line((0., 0.), (0., 0., .08), 2.),
        W.line((back, 0.), duration=max(4., abs(back) / W.APPROACH_M_S)), W.hold(2.))
    moves[first:] = [(W.rotated(h, yaw_rad), W.rotated(b, yaw_rad)) for h, b in moves[first:]]

    end = sum((np.array(b['by'][:2]) for _, b in moves if 'by' in b), np.zeros(2)) + sum(
        (np.array(b['points'][-1][:2]) for _, b in moves if 'points' in b), np.zeros(2))
    hx, hy, hyaw = home
    delta = (Rotation.from_euler('z', hyaw) * (Rotation.from_euler('z', yaw_rad) * Rotation.from_euler('y', pitch_deg, degrees=True)).inv()).as_rotvec()
    home_s = round(float(max(8., np.linalg.norm(end - [hx, hy]) / W.APPROACH_M_S, abs(math.degrees(hyaw - yaw_rad)) / 4.)), 2)
    carried_home = W.turn_z(hyaw, W.CARRY_POSE) - W.CARRY_POSE
    hand_home = {'type': 'line', 'to': [round(float(hx + carried_home[0] - hand_offset[0]), 5), round(float(hy + carried_home[1] - hand_offset[1]), 5), 0.0],
                 'duration': home_s}
    if np.linalg.norm(delta) > 1e-9:
        hand_home['rotate'] = {'axis': [round(float(v), 6) for v in delta / np.linalg.norm(delta)],
                               'angle_deg': round(float(np.degrees(np.linalg.norm(delta))), 4)}
    body_home = {'type': 'line', 'to': [round(float(hx), 5), round(float(hy), 5), 0.0], 'duration': home_s}
    if abs(hyaw - yaw_rad) > 1e-6:
        body_home['rotate'] = {'axis': [0, 0, 1], 'angle_deg': round(math.degrees(hyaw - yaw_rad), 4)}
    add('Return to the start, then arms down' if not any(home) else 'Return to the very first start, then arms down', (hand_home, body_home), W.hold(1.))

    template = yaml.safe_load(TEMPLATE.read_text())
    options = {k: v for k, v in template['options'].items() if not k.startswith('base_reference')}
    options.update(base_reference_cost=1000, base_reference_yaw_cost=500)
    return dict(name=f'trace_line_{shape}', frame='start',
                hands={'right': [h for h, _ in moves], 'left': 'hold'}, base=[b for _, b in moves],
                options=options, stages=stages, area_view=view, park=True,
                plan=dict(shape=shape, line_m=round(float(np.sum(np.linalg.norm(np.diff(centre, axis=0), axis=1))), 3),
                          path_m=round(float(hand_arc[-1]), 3), trace_s=duration, hand_uv=hand.tolist(), speed_m_s=round(speed_m_s, 4), strokes_per_s=round(float(1 / circle_s if shape == 'circle' else speed_m_s * (len(centre) * STEP_M / hand_arc[-1]) / period_m), 2),
                          base_sideways_m=round(float(np.ptp(base[:, 0])), 3)))


def ink_rectangle(ink_uv, info, radius_m, leg_u_m, max_under_m=.11, max_sideways_m=.50, margin_m=.02, pad=None, tags_uv=(), tag_size_m=.10,
                  tag_keepout_m=.03):
    """The rectangle (u_lo, u_hi, v_lo, v_hi, ink_inside, ink_outside) that the circle rows will wipe: the bounding box of
    the ink the robot can reach (plus a margin), cut down to what the rows can cover. ink_uv is [u, v] per mark pixel
    or point; counts are of those points that end up inside / are left alone (out of reach or past the limits)."""
    pad_depth, pad_width = pad or yaml.safe_load(ERASER.read_text())['pad_size_m']
    ink = np.asarray(ink_uv, float)
    reachable = ink[reach.contains(info, ink)]
    if len(reachable) == 0:
        raise ValueError('No marks inside the area the robot can reach')
    reach_v = radius_m + pad_depth / 2
    half = radius_m + pad_width / 2
    u_lo, v_lo = reachable.min(axis=0) - margin_m
    u_hi, v_hi = reachable.max(axis=0) + margin_m
    v_lo = max(v_lo, 0.)
    v_hi = min(v_hi, W.GRASP_AHEAD_M - W.FRONT_M + max_under_m + reach_v)      # the far row's chassis stays within max_under
    width_cap = max_sideways_m + 2 * half
    if leg_u_m is not None:       # the chassis, following the hand to the right edge, keeps clear of the right leg
        width_cap = min(width_cap, leg_u_m - u_lo - W.LEG_CLEARANCE_M + W.HAND_RIGHT_M - W.CHASSIS_HALF_WIDTH_M + half)
    u_hi = min(u_hi, u_lo + width_cap)
    if u_hi - u_lo < 2 * half + .04:                     # the rows need some travel: widen about the middle
        centre = (u_lo + u_hi) / 2
        u_lo, u_hi = centre - half - .02, centre + half + .02
    # Never wipe a tag (it is how the sheet is found): where the rectangle runs into one, cut it back on the side
    # that gives up the fewer marks.
    def lost(box):
        return int(((ink[:, 0] >= box[0]) & (ink[:, 0] <= box[1]) & (ink[:, 1] >= box[2]) & (ink[:, 1] <= box[3])).sum())
    for tu, tv in np.asarray(tags_uv, float).reshape(-1, 2):
        keep = tag_size_m / 2 + tag_keepout_m
        if not (u_lo < tu + keep and u_hi > tu - keep and v_lo < tv + keep and v_hi > tv - keep):
            continue
        cuts = []                                   # (marks lost, new box)
        if tu - keep > u_lo + 2 * half:
            cuts.append((lost((tu - keep, u_hi, v_lo, v_hi)), (u_lo, tu - keep, v_lo, v_hi)))
        if tu + keep < u_hi - 2 * half:
            cuts.append((lost((u_lo, tu + keep, v_lo, v_hi)), (tu + keep, u_hi, v_lo, v_hi)))
        if tv - keep > v_lo + .05:
            cuts.append((lost((u_lo, u_hi, tv - keep, v_hi)), (u_lo, u_hi, v_lo, tv - keep)))
        if tv + keep < v_hi - .05:
            cuts.append((lost((u_lo, u_hi, v_lo, tv + keep)), (u_lo, u_hi, tv + keep, v_hi)))
        if cuts:
            u_lo, u_hi, v_lo, v_hi = min(cuts, key=lambda c: c[0])[1]
    inside = ((ink[:, 0] >= u_lo) & (ink[:, 0] <= u_hi) & (ink[:, 1] >= v_lo) & (ink[:, 1] <= v_hi)).sum()
    return float(u_lo), float(u_hi), float(v_lo), float(v_hi), int(inside), int(len(ink) - inside)


def build_approach(view, gap_m, yaw_rad, standoff_m, speed_m_s=W.APPROACH_M_S, retract_m=0.):
    """A plan that only drives the base straight toward the table, facing it, until its front is standoff_m from the edge,
    with the arms in the carry pose and the wrist unturned. The robot then looks at the sheet from there
    (scripts/trace_line.sh --close). Nothing wipes; the arms stay up."""
    if standoff_m < .30:
        raise ValueError('Stand at least 0.30 m from the table edge')
    drive = max(0., gap_m - standoff_m)
    position = np.array([drive, 0.])
    shift = W.turn_z(yaw_rad, position)
    carried = W.turn_z(yaw_rad, W.CARRY_POSE) - W.CARRY_POSE
    seconds = round(float(max(6., drive / speed_m_s, abs(math.degrees(yaw_rad)) / 4.)), 2)
    hand = {'type': 'line', 'by': [round(float(shift[0] + carried[0] - retract_m), 5), round(float(shift[1] + carried[1]), 5), 0.0],
            'duration': seconds}      # retract_m: the hand is held back while it looks, out of the camera's view of the sheet
    body = {'type': 'line', 'by': [round(float(shift[0]), 5), round(float(shift[1]), 5), 0.0], 'duration': seconds}
    if abs(yaw_rad) > 1e-6:
        axis = {'axis': [0, 0, 1], 'angle_deg': round(math.degrees(yaw_rad), 4)}
        hand['rotate'], body['rotate'] = dict(axis), dict(axis)
    template = yaml.safe_load(TEMPLATE.read_text())
    options = {k: v for k, v in template['options'].items() if not k.startswith('base_reference')}
    options.update(base_reference_cost=1000, base_reference_yaw_cost=500)
    return dict(name='approach_close', frame='start', hands={'right': [W.hold(1.)[0], hand, W.hold(2.)[0]], 'left': 'hold'},
                base=[W.hold(1.)[1], body, W.hold(2.)[1]], options=options,
                stages=[['Approach: drive close to the table and face it', 0., round(3 + seconds, 2)]],
                area_view=view, plan=dict(shape='approach', drive_m=round(drive, 3), standoff_m=standoff_m))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    wipe = yaml.safe_load(ERASER.read_text()).get('wipe', {})
    parser.add_argument('--table-file', required=True, help='the sensed table description (runs/<run>/sensed_table.yaml)')
    parser.add_argument('--evidence', help="the sensing frame and tag detections (default: <table-file stem>_evidence)")
    parser.add_argument('--squiggle-file', help='JSON list of [u, v] sheet points instead of the camera (simulation)')
    parser.add_argument('--shape', choices=('v', 'circle', 'line', 'rect', 'hover'), default='v', help='v: zigzag across the line; circle: small circles whose centre follows the line; rect: bound all the marks in a rectangle and wipe it in rows of circles')
    parser.add_argument('--rect-radius', type=float, default=.08, help='rect: circle radius, m (the same as scripts/make_wipe_area.py)')
    parser.add_argument('--rect-creep', type=float, default=.03, help='rect: metres along the row per turn')
    parser.add_argument('--hover-hold', type=float, default=120., help='hover: seconds to hold the pad above the table')
    parser.add_argument('--liftoff', type=float, default=.03, help='hover: how far above touch to hold the pad, m')
    parser.add_argument('--retract', type=float, default=0., help='with --close: hold the hand this far back (m) while the camera looks, so it does not block the sheet')
    parser.add_argument('--margin', type=float, default=.02, help='rect: extra margin around the marks, m')
    parser.add_argument('--radius', type=float, default=.0512, help='circle radius, m: 64%% of the original wipe circle (0.08), 80%% of the first trace circle (0.064)')
    parser.add_argument('--advance', type=float, default=.022, help='circles: metres of line per turn')
    parser.add_argument('--extend', type=float, default=.05, help='circles: carry the line on this far past each end (m) so the ends are scrubbed, not circled round')
    parser.add_argument('--circle-time', type=float, default=3.6, help='circles: seconds per turn')
    parser.add_argument('--amplitude', type=float, default=.025, help='half-width of the weave, m: 0.025 is 5 cm peak to peak')
    parser.add_argument('--period', type=float, default=.02, help='length of one V or circle along the line, m')
    parser.add_argument('--accel', type=float, default=ACCEL_M_S2, help='hand acceleration allowed at the turns, m/s2: raise for a faster scrub')
    parser.add_argument('--speed', type=float, default=SPEED_M_S, help='hand speed along the weave, m/s')
    parser.add_argument('--width', type=float, default=.7)
    parser.add_argument('--depth', type=float, default=.5)
    parser.add_argument('--gap', type=float, default=.30)
    parser.add_argument('--pick-fraction', type=float, help='circle: a block sits this fraction (0-1) of the way along the line, counted in the direction the scrub '
                        'goes (always toward the left): the left hand picks it up before the scrub reaches it and puts it back after (scripts/scrub_pick.py)')
    parser.add_argument('--pick-object', type=float, nargs=2, metavar=('FORWARD', 'LEFT'), help='... or the block is here, m from where the base starts this plan (on the line)')
    parser.add_argument('--pick-height', type=float, default=None, help="the block's top above the table, m (default: Liam's bottle, 0.215)")
    parser.add_argument('--arms-up', action='store_true', help='the arms are already raised (the plan after the drive in): skip the 0.30 m swing-up clearance')
    parser.add_argument('--area-right', type=float, default=W.LAB_AREA_RIGHT_M)
    parser.add_argument('--leg-right', type=float, default=W.LAB_TABLE_LEG_RIGHT_M,
                        help='right leg inner face, m right of the film corner')
    parser.add_argument('--max-under', type=float, default=.11)
    parser.add_argument('--max-sideways', type=float, default=.50, help='how far the base may slide sideways, m')
    parser.add_argument('--yaw-correct', type=float, default=0.)
    parser.add_argument('--pitch', type=float, default=wipe.get('pitch_deg', W.PITCH_DOWN_DEG))
    parser.add_argument('--lift', type=float)
    parser.add_argument('--height-offset', type=float, default=wipe.get('height_offset_m'))
    parser.add_argument('--press', type=float, default=wipe.get('press_m', 0.))
    parser.add_argument('--value-drop', type=float, default=30, help='marks are this much darker (0-255) than the sheet')
    parser.add_argument('--saturation', type=float, default=90, help='... or more saturated than this (0-255)')
    parser.add_argument('--home', default='0,0,0', help='where to return to at the end, "x,y,yaw" in metres and radians in the frame of the\n                        plan start (the robot\'s very first position, seen from where it stands now)')
    parser.add_argument('--approach-only', action='store_true',
                        help='plan only a drive close to the table (no line needed): look at the sheet from there, then plan the scrub')
    parser.add_argument('--standoff', type=float, default=.38, help='with --approach-only: stop with the base front this far from the table edge, m')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    gap, corner_right, yaw, height, table_view = W.table_geometry(args.table_file, math.radians(args.yaw_correct))
    drop, _ = W.touch_drop(height, table_view['sensed'], args.lift, args.height_offset, args.press)
    corner_right += args.area_right
    n, r = W.turn_z(yaw, (1, 0)), W.turn_z(yaw, (0, -1))
    corner = n * (gap + W.FRONT_M) + r * corner_right
    at = lambda u, v: [round(float(c), 4) for c in corner + r * u + n * v]
    leg_u = None if args.leg_right is None else args.leg_right - args.area_right
    view = dict(table_view, area=[at(0, 0), at(args.width, 0), at(args.width, args.depth), at(0, args.depth)],
                corner=at(0, 0), right=[round(float(c), 6) for c in r], inward=[round(float(c), 6) for c in n],
                width=args.width, depth=args.depth, leg=None if leg_u is None else at(leg_u, .02))
    if args.approach_only:
        document = build_approach(view, gap, yaw, args.standoff, retract_m=args.retract)
        Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
        return print(f"drive {document['plan']['drive_m']:.2f} m toward the table to stand {args.standoff:.2f} m from its edge; arms stay up")
    info = reach.reach_mask(reach.to_uv(view, view['table']), leg_u, args.max_under)
    if args.shape == 'hover':       # no marks needed: hold the pad above the table at the first row, to measure the hover from here
        document = W.build(.30, .20, gap, corner_right + .30, leg_u - .30 if leg_u is not None else None, .08, .03, args.circle_time,
                           args.max_under, pitch_deg=args.pitch, yaw_rad=yaw, table_view=table_view, drop_m=drop, v0_m=.15,
                           home=tuple(float(v) for v in args.home.split(',')), liftoff_m=args.liftoff, hover_hold_s=args.hover_hold, hand_offset=(-args.retract, 0.), arms_up=args.arms_up)
        document['plan']['hand_offset'] = [-args.retract, 0.]     # where the hand starts relative to the carry pose (the monitor draws from there)
        Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
        return print(f'hover test: the pad holds {1000 * args.liftoff:.0f} mm above where the plan expects it to touch for {args.hover_hold:.0f} s')
    view['reach'] = [[[round(float(x), 4) for x in p] for p in reach.to_odom(view, poly)] for poly in reach.polygons(info)]

    found = None
    if args.squiggle_file:
        full = np.asarray(json.loads(Path(args.squiggle_file).read_text()), float)
        ink = full
    else:
        import dirt_map
        evidence = args.evidence or str(Path(args.table_file).with_name(Path(args.table_file).stem + '_evidence'))
        found = dirt_map.marks_from_evidence(evidence, view, value_drop=args.value_drop, saturation=args.saturation)
        rows, cols = np.nonzero(found['mask'])
        ink = np.c_[found['u0'] + cols * found['res'], found['v0'] + rows * found['res']]
        full = ink if args.shape == 'rect' else dirt_map.squiggle(found['mask'], found['u0'], found['v0'])
        view['dirt'] = [[[round(float(x), 4) for x in p] for p in reach.to_odom(view, c)]
                        for c in dirt_map.contours_uv(found['mask'], found['u0'], found['v0'])]
        print(f"tags registered to {found['registration_mm']:.1f} mm; {int(found['mask'].sum())} mark pixels "
              f"({found['mask'].sum() * 4 / 100:.0f} cm2)")
    if args.shape == 'rect':
        return rect_plan(args, view, info, found, ink, gap, corner_right, yaw, leg_u, drop, table_view,
                         evidence if found is not None else None)
    if len(full) < 10:
        raise SystemExit('No line found on the sheet: draw one with a dark or coloured marker, or lower --value-drop')
    inside, left_out = longest_inside(full, info, args.radius if args.shape == 'circle' else 0.)
    view['trace'] = [[round(float(x), 4) for x in p] for p in reach.to_odom(view, full[::5])]
    if len(inside) >= 10:
        trimmed = longest_within_span(inside, args.max_sideways - .03)
        left_out += float(np.sum(np.linalg.norm(np.diff(inside, axis=0), axis=1)) - np.sum(np.linalg.norm(np.diff(trimmed, axis=0), axis=1)))
        inside = trimmed
    if len(inside) < 10:
        raise SystemExit('The line is all outside the area the robot can reach (hatched on the monitor)')
    print(f'line {np.sum(np.linalg.norm(np.diff(full, axis=0), axis=1)) * 100:.0f} cm long; '
          f'{left_out * 100:.0f} cm of it is out of reach and will be left alone')
    if args.shape == 'circle' and args.extend > 0:
        before = len(inside)
        inside = extend_ends(inside, args.extend, info, args.radius, args.max_sideways - .005)
        print(f'carried the line on {100 * (len(inside) - before) * STEP_M:.0f} cm past its ends (both together) so the circles scrub them')
    view['followed'] = [[round(float(x), 4) for x in q] for q in reach.to_odom(view, inside[::3])]
    picking = args.pick_fraction is not None or args.pick_object is not None
    if picking and args.shape != 'circle':
        raise SystemExit('--pick-fraction / --pick-object work with --shape circle')
    if picking and inside[0, 0] < inside[-1, 0]:
        inside = inside[::-1]        # the left hand reaches the block while the scrub travels leftward (u falls toward the left)
    document = build_trace(inside, view, gap, corner_right, yaw, leg_u, args.shape, args.amplitude, args.period,
                           args.speed, args.accel, args.pitch, drop, args.max_under, args.max_sideways,
                           args.radius, args.advance, args.circle_time,
                           tuple(float(v) for v in args.home.split(',')), (-args.retract, 0.), args.arms_up)
    document['plan']['left_out_m'] = round(float(left_out), 3)
    document['plan']['hand_offset'] = [-args.retract, 0.]     # where the hand starts relative to the carry pose (the monitor draws from there)
    block_uv = None
    if picking:
        import scrub_pick
        options = {} if args.pick_height is None else dict(object_height_m=args.pick_height)
        try:
            done = scrub_pick.add_pick_and_place(document, object_xy=args.pick_object, at_fraction=args.pick_fraction,
                                                 lift_m=args.lift or .365, table_height_m=height, **options)
        except ValueError as error:
            raise SystemExit(f'cannot add the pick: {error}')
        block_uv = reach.to_uv(view, [done['object_xy']])[0]
        print(f"block goes at {np.round(done['object_xy'], 3).tolist()} (green circle on the plan photo): picked "
              f"{'during the scrub' if done['inline'] else 'with the scrub paused (pad lifted)'}, slides "
              f"{[round(x, 2) for x in done['slides_m']]} m, held {done['held_s']:.0f} s, {done['extra_s']:.0f} s longer")
    if found is not None:
        # The real frame the plan was made from, with the planned centre line in red, the whole detected line in
        # white and the hand's path in orange (and the block's spot in green): the monitor shows it next to the plan.
        hand_uv = document['plan'].pop('hand_uv')
        circle = [] if block_uv is None else [(np.c_[block_uv[0] + .035 * np.cos(np.linspace(0, 6.3, 40)),
                                                     block_uv[1] + .035 * np.sin(np.linspace(0, 6.3, 40))], (0, 200, 0), 4)]
        dirt_map.overlay_on_frame(evidence, found['H'], [(full[::3], (255, 255, 255), 1), (hand_uv[::6], (0, 140, 255), 1),
                                                        (inside[::3], (0, 0, 255), 3)] + circle, Path(args.output).with_name('plan_overlay.jpg'))
    document['plan'].pop('hand_uv', None)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    p = document['plan']
    print(f"following {100 * p['line_m']:.0f} cm of line with {args.shape} strokes: {p['path_m']:.2f} m of path, "
          f"{p['trace_s']:.0f} s at {100 * p['speed_m_s']:.1f} cm/s ({p['strokes_per_s']:.1f} strokes/s); base slides {100 * p['base_sideways_m']:.0f} cm sideways")


def rect_plan(args, view, info, found, ink, gap, corner_right, yaw, leg_u, drop, table_view, evidence):
    """Everything written on the sheet: bound the reachable marks in a rectangle and wipe it in as many rows of
    circles as its depth needs (make_wipe_area's plan, over just that rectangle)."""
    try:
        u_lo, u_hi, v_lo, v_hi, inside, outside = ink_rectangle(ink, info, args.rect_radius, leg_u, args.max_under,
                                                                args.max_sideways, args.margin,
                                                                tags_uv=reach.to_uv(view, [t[1:3] for t in table_view.get('tags', [])]) if table_view.get('tags') else (),
                                                                tag_size_m=table_view.get('tag_size', .10))
    except ValueError as error:
        raise SystemExit(f'{error}: draw inside the solid area shown on the monitor')
    width, depth = u_hi - u_lo, v_hi - v_lo
    home = tuple(float(v) for v in args.home.split(','))
    document = W.build(width, depth, gap, corner_right + u_lo, None if leg_u is None else leg_u - u_lo, args.rect_radius,
                       args.rect_creep, args.circle_time, args.max_under, pitch_deg=args.pitch, yaw_rad=yaw,
                       table_view=table_view, drop_m=drop, v0_m=v_lo, home=home, hand_offset=(-args.retract, 0.), arms_up=args.arms_up)
    area = document['area_view']
    area['reach'] = view['reach']
    if 'dirt' in view:
        area['dirt'] = view['dirt']
    document['name'] = f'trace_rect_{width:.2f}x{depth:.2f}'
    left_pct = 100 * outside / max(inside + outside, 1)
    document['plan'].update(shape='rect', rect_uv=[round(u_lo, 4), round(v_lo, 4), round(u_hi, 4), round(v_hi, 4)],
                            rows=len(document['plan']['row_centres_v']), left_out_pct=round(left_pct, 1))
    document['plan']['coverage_pct'] = round(100 * W.coverage(document), 1)
    if evidence is not None:
        import dirt_map
        box = np.array([[u_lo, v_lo], [u_hi, v_lo], [u_hi, v_hi], [u_lo, v_hi], [u_lo, v_lo]])
        dense = np.concatenate([np.linspace(a, b, 30) for a, b in zip(box[:-1], box[1:])])
        contours = dirt_map.contours_uv(found['mask'], found['u0'], found['v0'])
        dirt_map.overlay_on_frame(evidence, found['H'], [*[(c, (255, 255, 255), 1) for c in contours], (dense, (0, 0, 255), 3)],
                                  Path(args.output).with_name('plan_overlay.jpg'))
    document['plan']['hand_offset'] = [-args.retract, 0.]     # where the hand starts relative to the carry pose (the monitor draws from there)
    Path(args.output).write_text(yaml.safe_dump(document, sort_keys=False))
    p = document['plan']
    print(f"marks fill {100 * width:.0f} x {100 * depth:.0f} cm of the sheet ({left_pct:.0f}% of the marks are out of reach and will be "
          f"left alone): {p['rows']} rows of circles, {100 * p['sideways_travel']:.0f} cm sideways per row, nominal pad coverage {p['coverage_pct']:.0f}%")


if __name__ == '__main__':
    main()
